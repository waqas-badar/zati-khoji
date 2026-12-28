package com.zatikhoji.util;

import com.zatikhoji.core.embedding.AudioPreprocessor;
import com.zatikhoji.core.embedding.ImagePreprocessor;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.TimeUnit;
import java.util.stream.Stream;

/**
 * Media decoder using system {@code ffmpeg} (or {@code ~/.zati-khoji/bin/ffmpeg})
 * for audio PCM extraction and video keyframe sampling, with a pure-Java WAV fallback.
 */
public final class MediaDecoder {

    private static final Logger LOGGER = LoggerFactory.getLogger(MediaDecoder.class);
    private static final int MAX_DECODE_SECONDS = 120;

    public record VideoFrame(double timestampSeconds, BufferedImage image) {
    }

    private MediaDecoder() {
    }

    public static String resolveFfmpegExecutable() {
        String exeName = System.getProperty("os.name", "").toLowerCase(Locale.ROOT).contains("win")
                ? "ffmpeg.exe"
                : "ffmpeg";
        Path localBin = Path.of(System.getProperty("user.home"), ".zati-khoji", "bin", exeName);
        if (Files.isRegularFile(localBin)) {
            return localBin.toAbsolutePath().toString();
        }
        return "ffmpeg";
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
     * Decodes any audio or video file's audio track into 16 kHz mono PCM normalized to {@code [-1.0, 1.0]}.
     * Uses pure Java for {@code .wav} files and {@code ffmpeg} for all other formats.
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
        int sampleCount = raw.length / 2;
        float[] samples = new float[sampleCount];
        for (int i = 0; i < sampleCount; i++) {
            short s = (short) ((raw[i * 2] & 0xFF) | (raw[i * 2 + 1] << 8));
            samples[i] = s / 32768.0f;
        }
        return samples;
    }

    /**
     * Extracts uniformly sampled video keyframes at {@code intervalSeconds} intervals (capped at {@code maxFrames})
     * scaled to {@code 384x384} for EmbeddingGemma 2's Vision/Video encoder.
     */
    public static List<VideoFrame> extractVideoKeyframes(
            Path videoPath,
            double intervalSeconds,
            int maxFrames
    ) throws IOException {
        Objects.requireNonNull(videoPath, "videoPath must not be null");
        if (intervalSeconds <= 0 || maxFrames <= 0) {
            return List.of();
        }

        Path tempDir = Files.createTempDirectory("zati-khoji-frames-");
        try {
            String fpsExpr = String.format(Locale.ROOT, "fps=1/%.2f,scale=%d:%d",
                    intervalSeconds, ImagePreprocessor.DEFAULT_VISION_SIZE, ImagePreprocessor.DEFAULT_VISION_SIZE);
            Path outputPattern = tempDir.resolve("frame_%05d.png");

            ProcessBuilder pb = new ProcessBuilder(
                    resolveFfmpegExecutable(),
                    "-v", "error",
                    "-i", videoPath.toAbsolutePath().toString(),
                    "-vf", fpsExpr,
                    "-frames:v", String.valueOf(maxFrames),
                    outputPattern.toString()
            );
            pb.redirectErrorStream(true);

            Process process = pb.start();
            try (InputStream ignored = process.getInputStream()) {
                ignored.transferTo(java.io.OutputStream.nullOutputStream());
            }

            try {
                boolean finished = process.waitFor(MAX_DECODE_SECONDS, TimeUnit.SECONDS);
                if (!finished) {
                    process.destroyForcibly();
                    throw new IOException("ffmpeg timed out extracting keyframes from " + videoPath);
                }
            } catch (InterruptedException e) {
                process.destroyForcibly();
                Thread.currentThread().interrupt();
                throw new IOException("Interrupted while extracting keyframes from " + videoPath, e);
            }

            List<Path> frameFiles;
            try (Stream<Path> stream = Files.list(tempDir)) {
                frameFiles = stream
                        .filter(p -> p.getFileName().toString().endsWith(".png"))
                        .sorted(Comparator.comparing(p -> p.getFileName().toString()))
                        .toList();
            }

            List<VideoFrame> frames = new ArrayList<>(frameFiles.size());
            for (int i = 0; i < frameFiles.size(); i++) {
                BufferedImage img = ImagePreprocessor.loadImage(frameFiles.get(i));
                frames.add(new VideoFrame(i * intervalSeconds, img));
            }
            return frames;
        } finally {
            deleteDirectoryQuietly(tempDir);
        }
    }

    private static void deleteDirectoryQuietly(Path dir) {
        try (Stream<Path> walk = Files.walk(dir)) {
            walk.sorted(Comparator.reverseOrder()).forEach(p -> {
                try {
                    Files.deleteIfExists(p);
                } catch (IOException ignored) {
                }
            });
        } catch (IOException ignored) {
        }
    }
}
