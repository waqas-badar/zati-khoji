package com.zatikhoji.util;

import com.zatikhoji.core.embedding.AudioPreprocessor;
import com.zatikhoji.core.embedding.ImagePreprocessor;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;

/**
 * Streaming media decoder using system {@code ffmpeg} (or {@code ~/.zati-khoji/bin/ffmpeg})
 * via {@code pipe:1} for constant-RAM audio PCM and raw RGB24 video keyframe extraction,
 * with a pure-Java WAV fallback.
 */
public final class MediaDecoder {

    private static final Logger LOGGER = LoggerFactory.getLogger(MediaDecoder.class);
    private static final long PURE_JAVA_WAV_MAX_BYTES = 50L * 1024 * 1024;
    private static final int MAX_DECODE_SECONDS = 120;

    public record VideoFrame(double timestampSeconds, BufferedImage image) {
    }

    @FunctionalInterface
    public interface AudioSegmentConsumer {
        void accept(int startSeconds, int endSeconds, float[] pcm16k);
    }

    @FunctionalInterface
    public interface VideoClipConsumer {
        void accept(int startSeconds, int endSeconds, List<BufferedImage> frames);
    }

    private MediaDecoder() {
    }

    public static String resolveFfmpegExecutable() {
        boolean isWin = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win");
        String exeName = isWin ? "ffmpeg.exe" : "ffmpeg";
        Path localBin = Path.of(System.getProperty("user.home"), ".zati-khoji", "bin", exeName);
        if (Files.isRegularFile(localBin)) {
            return localBin.toAbsolutePath().toString();
        }
        if (isWin) {
            String localAppData = System.getenv("LOCALAPPDATA");
            if (localAppData != null && !localAppData.isBlank()) {
                Path wingetLink = Path.of(localAppData, "Microsoft", "WinGet", "Links", "ffmpeg.exe");
                if (Files.isRegularFile(wingetLink)) {
                    return wingetLink.toAbsolutePath().toString();
                }
            }
        }
        return "ffmpeg";
    }

    public static String resolveFfprobeExecutable() {
        String ffmpeg = resolveFfmpegExecutable();
        if (ffmpeg.endsWith("ffmpeg.exe")) {
            Path sibling = Path.of(ffmpeg.substring(0, ffmpeg.length() - "ffmpeg.exe".length()) + "ffprobe.exe");
            if (Files.isRegularFile(sibling)) {
                return sibling.toAbsolutePath().toString();
            }
        } else if (ffmpeg.endsWith("ffmpeg") && !ffmpeg.equals("ffmpeg")) {
            Path sibling = Path.of(ffmpeg.substring(0, ffmpeg.length() - "ffmpeg".length()) + "ffprobe");
            if (Files.isRegularFile(sibling)) {
                return sibling.toAbsolutePath().toString();
            }
        }
        return "ffprobe";
    }

    public static boolean isFfmpegAvailable() {
        try {
            Process p = new ProcessBuilder(resolveFfmpegExecutable(), "-version")
                    .redirectErrorStream(true)
                    .start();
            boolean finished = p.waitFor(5, TimeUnit.SECONDS);
            return finished && p.exitValue() == 0;
        } catch (IOException | InterruptedException e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            return false;
        }
    }

    /**
     * Probes total media duration in seconds using {@code ffprobe}, or returns {@code -1.0} if unavailable.
     */
    public static double probeDurationSeconds(Path mediaPath) {
        if (mediaPath == null) {
            return -1.0;
        }
        try {
            Process p = new ProcessBuilder(
                    resolveFfprobeExecutable(),
                    "-v", "error",
                    "-show_entries", "format=duration",
                    "-of", "default=noprint_wrappers=1:nokey=1",
                    mediaPath.toAbsolutePath().toString()
            ).redirectErrorStream(true).start();

            String output;
            try (InputStream in = p.getInputStream()) {
                output = new String(in.readAllBytes(), StandardCharsets.UTF_8).trim();
            }
            boolean finished = p.waitFor(10, TimeUnit.SECONDS);
            if (!finished) {
                p.destroyForcibly();
                return -1.0;
            }
            if (p.exitValue() == 0 && !output.isBlank()) {
                double val = Double.parseDouble(output.lines().findFirst().orElse("").trim());
                return Double.isFinite(val) && val > 0 ? val : -1.0;
            }
        } catch (Exception ignored) {
            // Fall back to default sampling interval
        }
        return -1.0;
    }

    /**
     * Streams 16 kHz mono PCM audio in fixed sliding windows (e.g. 30s with 5s overlap) directly
     * from {@code ffmpeg pipe:1} in constant O(1) RAM (~2 MB regardless of file duration).
     */
    public static void streamAudioSegmentsPcm16k(
            Path mediaPath,
            int segmentSeconds,
            int overlapSeconds,
            BooleanSupplier isCancelled,
            AudioSegmentConsumer consumer
    ) throws IOException {
        Objects.requireNonNull(mediaPath, "mediaPath must not be null");
        Objects.requireNonNull(consumer, "consumer must not be null");
        BooleanSupplier cancelCheck = isCancelled != null ? isCancelled : () -> false;

        int segmentSamples = Math.max(1, segmentSeconds) * AudioPreprocessor.SAMPLE_RATE;
        int stepSamples = Math.max(1, segmentSeconds - Math.max(0, overlapSeconds)) * AudioPreprocessor.SAMPLE_RATE;
        int minTrailingSamples = AudioPreprocessor.SAMPLE_RATE / 4; // 0.25s

        String fileName = mediaPath.getFileName() != null
                ? mediaPath.getFileName().toString().toLowerCase(Locale.ROOT)
                : "";

        // Pure-Java WAV path for normal WAV files (works even without FFmpeg installed)
        if (fileName.endsWith(".wav") && Files.size(mediaPath) <= PURE_JAVA_WAV_MAX_BYTES) {
            try {
                float[] pcm16k = AudioPreprocessor.readWavMono16k(mediaPath);
                emitPcmArraySegments(pcm16k, segmentSamples, stepSamples, minTrailingSamples, cancelCheck, consumer);
                return;
            } catch (IOException e) {
                LOGGER.debug("Pure-Java WAV decode failed for {}, falling back to ffmpeg: {}", mediaPath, e.getMessage());
            }
        }

        ProcessBuilder pb = new ProcessBuilder(
                resolveFfmpegExecutable(),
                "-v", "error",
                "-i", mediaPath.toAbsolutePath().toString(),
                "-vn",
                "-ac", "1",
                "-ar", String.valueOf(AudioPreprocessor.SAMPLE_RATE),
                "-f", "s16le",
                "pipe:1"
        );
        pb.redirectErrorStream(false);

        Process process = pb.start();
        drainStreamAsync(process.getErrorStream());

        int segmentBytes = segmentSamples * 2;
        int stepBytes = stepSamples * 2;
        int overlapBytes = Math.max(0, segmentBytes - stepBytes);
        byte[] windowBuf = new byte[segmentBytes];
        int bufferedBytes = 0;
        long windowStartSample = 0L;
        boolean emittedAny = false;

        try (InputStream stdout = process.getInputStream()) {
            while (!cancelCheck.getAsBoolean()) {
                int needed = segmentBytes - bufferedBytes;
                int bytesRead = readFullyOrEof(stdout, windowBuf, bufferedBytes, needed, cancelCheck);
                bufferedBytes += bytesRead;

                int validSamples = bufferedBytes / 2;
                boolean eof = (bytesRead < needed);

                if (validSamples > 0 && (!emittedAny || validSamples >= minTrailingSamples)) {
                    float[] pcm = bytesToFloatPcm(windowBuf, validSamples);
                    int startSec = (int) (windowStartSample / AudioPreprocessor.SAMPLE_RATE);
                    int endSec = Math.max(startSec + 1,
                            (int) Math.ceil((double) (windowStartSample + validSamples) / AudioPreprocessor.SAMPLE_RATE));
                    consumer.accept(startSec, endSec, pcm);
                    emittedAny = true;
                }

                if (eof || cancelCheck.getAsBoolean()) {
                    break;
                }

                if (overlapBytes > 0 && bufferedBytes >= stepBytes) {
                    System.arraycopy(windowBuf, stepBytes, windowBuf, 0, overlapBytes);
                    bufferedBytes = overlapBytes;
                } else {
                    bufferedBytes = 0;
                }
                windowStartSample += stepSamples;
            }
        } finally {
            if (cancelCheck.getAsBoolean()) {
                process.destroyForcibly();
            } else {
                try {
                    if (!process.waitFor(10, TimeUnit.SECONDS)) {
                        process.destroyForcibly();
                    }
                } catch (InterruptedException e) {
                    process.destroyForcibly();
                    Thread.currentThread().interrupt();
                }
            }
        }
    }

    /**
     * Streams uniformly sampled {@code 384x384} RGB24 video keyframes directly from
     * {@code ffmpeg pipe:1} in fixed clips (zero temp PNG files on disk, constant RAM).
     */
    public static void streamVideoKeyframeClips(
            Path videoPath,
            double intervalSeconds,
            int framesPerClip,
            BooleanSupplier isCancelled,
            VideoClipConsumer consumer
    ) throws IOException {
        Objects.requireNonNull(videoPath, "videoPath must not be null");
        Objects.requireNonNull(consumer, "consumer must not be null");
        if (intervalSeconds <= 0 || framesPerClip <= 0) {
            return;
        }
        BooleanSupplier cancelCheck = isCancelled != null ? isCancelled : () -> false;

        int width = ImagePreprocessor.DEFAULT_VISION_SIZE;
        int height = ImagePreprocessor.DEFAULT_VISION_SIZE;
        int frameBytes = width * height * 3;
        byte[] rawFrame = new byte[frameBytes];

        String fpsExpr = String.format(Locale.ROOT, "fps=1/%.3f,scale=%d:%d",
                intervalSeconds, width, height);

        ProcessBuilder pb = new ProcessBuilder(
                resolveFfmpegExecutable(),
                "-v", "error",
                "-i", videoPath.toAbsolutePath().toString(),
                "-vf", fpsExpr,
                "-f", "rawvideo",
                "-pix_fmt", "rgb24",
                "pipe:1"
        );
        pb.redirectErrorStream(false);

        Process process = pb.start();
        drainStreamAsync(process.getErrorStream());

        List<BufferedImage> clipFrames = new ArrayList<>(framesPerClip);
        int frameIndex = 0;
        double clipStartSec = 0.0;

        try (InputStream stdout = process.getInputStream()) {
            while (!cancelCheck.getAsBoolean()) {
                int read = readFullyOrEof(stdout, rawFrame, 0, frameBytes, cancelCheck);
                if (read < frameBytes) {
                    break;
                }
                if (clipFrames.isEmpty()) {
                    clipStartSec = frameIndex * intervalSeconds;
                }
                clipFrames.add(rgb24ToBufferedImage(rawFrame, width, height));
                frameIndex++;

                if (clipFrames.size() >= framesPerClip) {
                    int startSec = (int) Math.floor(clipStartSec);
                    int endSec = Math.max(startSec + 1, (int) Math.ceil(frameIndex * intervalSeconds));
                    consumer.accept(startSec, endSec, List.copyOf(clipFrames));
                    clipFrames.clear();
                }
            }

            if (!clipFrames.isEmpty() && !cancelCheck.getAsBoolean()) {
                int startSec = (int) Math.floor(clipStartSec);
                int endSec = Math.max(startSec + 1, (int) Math.ceil(frameIndex * intervalSeconds));
                consumer.accept(startSec, endSec, List.copyOf(clipFrames));
                clipFrames.clear();
            }
        } finally {
            if (cancelCheck.getAsBoolean()) {
                process.destroyForcibly();
            } else {
                try {
                    if (!process.waitFor(10, TimeUnit.SECONDS)) {
                        process.destroyForcibly();
                    }
                } catch (InterruptedException e) {
                    process.destroyForcibly();
                    Thread.currentThread().interrupt();
                }
            }
        }
    }

    /**
     * Convenience method for decoding small audio files completely into a single PCM array.
     */
    public static float[] decodeAudioToPcm16k(Path mediaPath) throws IOException {
        Objects.requireNonNull(mediaPath, "mediaPath must not be null");
        String fileName = mediaPath.getFileName() != null
                ? mediaPath.getFileName().toString().toLowerCase(Locale.ROOT)
                : "";

        if (fileName.endsWith(".wav")) {
            try {
                return AudioPreprocessor.readWavMono16k(mediaPath);
            } catch (IOException e) {
                LOGGER.debug("Pure-Java WAV decode failed for {}, falling back to ffmpeg: {}", mediaPath, e.getMessage());
            }
        }

        ProcessBuilder pb = new ProcessBuilder(
                resolveFfmpegExecutable(),
                "-v", "error",
                "-i", mediaPath.toAbsolutePath().toString(),
                "-vn",
                "-ac", "1",
                "-ar", String.valueOf(AudioPreprocessor.SAMPLE_RATE),
                "-f", "s16le",
                "pipe:1"
        );
        pb.redirectErrorStream(false);

        Process process = pb.start();
        drainStreamAsync(process.getErrorStream());
        ByteArrayOutputStream pcmBytes = new ByteArrayOutputStream();
        try (InputStream stdout = process.getInputStream()) {
            byte[] buf = new byte[32 * 1024];
            int read;
            while ((read = stdout.read(buf)) != -1) {
                pcmBytes.write(buf, 0, read);
            }
        }

        try {
            boolean finished = process.waitFor(MAX_DECODE_SECONDS, TimeUnit.SECONDS);
            if (!finished) {
                process.destroyForcibly();
                throw new IOException("ffmpeg timed out decoding audio from " + mediaPath);
            }
            if (process.exitValue() != 0 && pcmBytes.size() == 0) {
                return new float[0];
            }
        } catch (InterruptedException e) {
            process.destroyForcibly();
            Thread.currentThread().interrupt();
            throw new IOException("Interrupted while decoding audio from " + mediaPath, e);
        }

        byte[] raw = pcmBytes.toByteArray();
        return bytesToFloatPcm(raw, raw.length / 2);
    }

    private static void emitPcmArraySegments(
            float[] pcm16k,
            int segmentSamples,
            int stepSamples,
            int minTrailingSamples,
            BooleanSupplier cancelCheck,
            AudioSegmentConsumer consumer
    ) {
        if (pcm16k == null || pcm16k.length == 0) {
            return;
        }
        int start = 0;
        while (start < pcm16k.length && !cancelCheck.getAsBoolean()) {
            int end = Math.min(start + segmentSamples, pcm16k.length);
            if (end - start < minTrailingSamples && start > 0) {
                break;
            }
            float[] slice = Arrays.copyOfRange(pcm16k, start, end);
            int startSec = start / AudioPreprocessor.SAMPLE_RATE;
            int endSec = Math.max(startSec + 1, (int) Math.ceil((double) end / AudioPreprocessor.SAMPLE_RATE));
            consumer.accept(startSec, endSec, slice);
            if (end >= pcm16k.length) {
                break;
            }
            start += stepSamples;
        }
    }

    private static int readFullyOrEof(
            InputStream in, byte[] buf, int offset, int length, BooleanSupplier cancelCheck
    ) throws IOException {
        int totalRead = 0;
        while (totalRead < length && !cancelCheck.getAsBoolean()) {
            int n = in.read(buf, offset + totalRead, length - totalRead);
            if (n < 0) {
                break;
            }
            totalRead += n;
        }
        return totalRead;
    }

    private static float[] bytesToFloatPcm(byte[] raw, int sampleCount) {
        float[] samples = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++) {
            short s = (short) ((raw[i * 2] & 0xFF) | (raw[i * 2 + 1] << 8));
            samples[i] = s / 32768.0f;
        }
        return samples;
    }

    private static BufferedImage rgb24ToBufferedImage(byte[] rgb, int width, int height) {
        BufferedImage img = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
        int[] pixels = new int[width * height];
        int p = 0;
        for (int i = 0; i < pixels.length; i++) {
            int r = rgb[p++] & 0xFF;
            int g = rgb[p++] & 0xFF;
            int b = rgb[p++] & 0xFF;
            pixels[i] = (r << 16) | (g << 8) | b;
        }
        img.setRGB(0, 0, width, height, pixels, 0, width);
        return img;
    }

    private static void drainStreamAsync(InputStream errStream) {
        Thread drainer = new Thread(() -> {
            try (InputStream in = errStream) {
                in.transferTo(OutputStream.nullOutputStream());
            } catch (IOException ignored) {
            }
        }, "zati-khoji-ffmpeg-stderr");
        drainer.setDaemon(true);
        drainer.start();
    }
}
