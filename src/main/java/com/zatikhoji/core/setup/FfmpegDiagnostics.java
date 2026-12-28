package com.zatikhoji.core.setup;

import com.zatikhoji.util.MediaDecoder;

import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.util.Locale;
import java.util.concurrent.TimeUnit;

/**
 * Verifies {@code ffmpeg} availability and compatibility by running real sample
 * audio-PCM and video-frame commands rather than relying on version strings alone.
 */
public final class FfmpegDiagnostics {

    public enum Status {
        COMPATIBLE,
        INCOMPATIBLE,
        MISSING
    }

    public record CheckResult(
            Status status,
            String executablePath,
            String versionSummary,
            String message
    ) {
        public boolean isCompatible() {
            return status == Status.COMPATIBLE;
        }
    }

    private static final int TIMEOUT_SECONDS = 10;

    private FfmpegDiagnostics() {
    }

    public static CheckResult check() {
        return check(MediaDecoder.resolveFfmpegExecutable());
    }

    public static CheckResult check(String ffmpegExecutable) {
        String versionLine = readVersionLine(ffmpegExecutable);
        if (versionLine == null) {
            return new CheckResult(
                    Status.MISSING,
                    ffmpegExecutable,
                    null,
                    "FFmpeg was not found. Audio/Video formats (MP3, M4A, MP4, MKV) require FFmpeg; WAV works without it."
            );
        }

        // Sample test 1: generate 0.1s of 16kHz mono PCM audio via lavfi + s16le encoder
        boolean audioOk = runSampleCommand(
                ffmpegExecutable,
                "-v", "error",
                "-f", "lavfi",
                "-i", "anullsrc=r=16000:cl=mono",
                "-t", "0.1",
                "-f", "s16le",
                "pipe:1"
        );
        if (!audioOk) {
            return new CheckResult(
                    Status.INCOMPATIBLE,
                    ffmpegExecutable,
                    versionLine,
                    "Warning: FFmpeg was found (" + versionLine + "), but failed the 16 kHz PCM audio sample test. "
                            + "Audio/video indexing may not work properly with this build."
            );
        }

        // Sample test 2: generate 1 scaled 384x384 PNG frame via lavfi + scale filter
        boolean videoOk = runSampleCommand(
                ffmpegExecutable,
                "-v", "error",
                "-f", "lavfi",
                "-i", "color=c=black:s=64x64:d=0.1",
                "-frames:v", "1",
                "-vf", "scale=384:384",
                "-f", "image2pipe",
                "-vcodec", "png",
                "pipe:1"
        );
        if (!videoOk) {
            return new CheckResult(
                    Status.INCOMPATIBLE,
                    ffmpegExecutable,
                    versionLine,
                    "Warning: FFmpeg was found (" + versionLine + "), but failed the video keyframe scaling sample test. "
                            + "Video indexing may not work properly with this build."
            );
        }

        return new CheckResult(
                Status.COMPATIBLE,
                ffmpegExecutable,
                versionLine,
                "FFmpeg is installed and verified (" + versionLine + ")."
        );
    }

    /**
     * Attempts to install FFmpeg on Windows via winget (returns exit code, or -1 if unsupported OS).
     */
    public static int installViaPackageManager() throws IOException, InterruptedException {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("win")) {
            Process p = new ProcessBuilder(
                    "winget", "install",
                    "--id", "Gyan.FFmpeg",
                    "-e",
                    "--accept-source-agreements",
                    "--accept-package-agreements"
            ).redirectErrorStream(true).start();
            try (InputStream ignored = p.getInputStream()) {
                ignored.transferTo(java.io.OutputStream.nullOutputStream());
            }
            return p.waitFor();
        }
        return -1;
    }

    public static String manualInstallInstructions() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        if (os.contains("win")) {
            return "winget install --id Gyan.FFmpeg -e";
        }
        if (os.contains("mac")) {
            return "brew install ffmpeg";
        }
        return "sudo apt install ffmpeg";
    }

    private static String readVersionLine(String ffmpegExecutable) {
        try {
            Process p = new ProcessBuilder(ffmpegExecutable, "-version")
                    .redirectErrorStream(true)
                    .start();
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            try (InputStream is = p.getInputStream()) {
                is.transferTo(out);
            }
            boolean finished = p.waitFor(TIMEOUT_SECONDS, TimeUnit.SECONDS);
            if (!finished) {
                p.destroyForcibly();
                return null;
            }
            if (p.exitValue() != 0) {
                return null;
            }
            String full = out.toString();
            int nl = full.indexOf('\n');
            return (nl > 0 ? full.substring(0, nl) : full).trim();
        } catch (IOException | InterruptedException e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            return null;
        }
    }

    private static boolean runSampleCommand(String... command) {
        try {
            Process p = new ProcessBuilder(command).redirectErrorStream(false).start();
            ByteArrayOutputStream stdout = new ByteArrayOutputStream();
            try (InputStream is = p.getInputStream()) {
                is.transferTo(stdout);
            }
            boolean finished = p.waitFor(TIMEOUT_SECONDS, TimeUnit.SECONDS);
            if (!finished) {
                p.destroyForcibly();
                return false;
            }
            return p.exitValue() == 0 && stdout.size() > 0;
        } catch (IOException | InterruptedException e) {
            if (e instanceof InterruptedException) {
                Thread.currentThread().interrupt();
            }
            return false;
        }
    }
}
