package com.zatikhoji.core.setup;

import com.zatikhoji.core.config.AppVersion;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.time.Duration;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicLongArray;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Downloads version-pinned EmbeddingGemma 2 ONNX artifacts using Java's built-in {@link HttpClient}
 * with 4-way parallel byte-range chunking, crash-safe resume via {@code .part.N} files,
 * automatic transient retries, size validation, and cancellation support.
 */
public class ModelDownloadService {

    public static final int DEFAULT_CHUNK_COUNT = 4;
    public static final long DEFAULT_MULTICHUNK_THRESHOLD_BYTES = 10L * 1024 * 1024; // 10 MB
    private static final int MAX_RETRIES_PER_CHUNK = 3;
    private static final long PROGRESS_REPORT_INTERVAL_NANOS = 120_000_000L; // 120 ms
    private static final String USER_AGENT = "Zati-Khoji/" + AppVersion.CURRENT;

    public record DownloadProgress(
            String fileName,
            int fileIndex,
            int totalFiles,
            long bytesDownloaded,
            long totalBytes,
            long[] chunkDownloaded,
            long[] chunkTotals,
            double bytesPerSecond
    ) {
        public double fraction() {
            if (totalBytes <= 0) {
                return -1.0;
            }
            return Math.min(1.0, (double) bytesDownloaded / totalBytes);
        }

        public boolean isMultiChunk() {
            return chunkTotals != null && chunkTotals.length > 1;
        }

        public double chunkFraction(int index) {
            if (chunkTotals == null || chunkDownloaded == null
                    || index < 0 || index >= chunkTotals.length || chunkTotals[index] <= 0) {
                return 0.0;
            }
            return Math.min(1.0, (double) chunkDownloaded[index] / chunkTotals[index]);
        }
    }

    private record ProbeResult(long contentLength, boolean supportsRanges) {
    }

    private static final class RangeNotSupportedException extends IOException {
        RangeNotSupportedException(String message) {
            super(message);
        }
    }

    private final HttpClient httpClient;
    private final int chunkCount;
    private final long multiChunkThresholdBytes;

    public ModelDownloadService() {
        this(DEFAULT_CHUNK_COUNT, DEFAULT_MULTICHUNK_THRESHOLD_BYTES);
    }

    ModelDownloadService(int chunkCount, long multiChunkThresholdBytes) {
        this.chunkCount = Math.max(1, chunkCount);
        this.multiChunkThresholdBytes = Math.max(1L, multiChunkThresholdBytes);
        this.httpClient = HttpClient.newBuilder()
                .followRedirects(HttpClient.Redirect.NORMAL)
                .connectTimeout(Duration.ofSeconds(20))
                .build();
    }

    public void downloadArtifacts(
            List<ModelRegistry.ModelArtifact> artifacts,
            Path modelDir,
            BooleanSupplier isCancelled,
            Consumer<DownloadProgress> progressCallback
    ) throws IOException, InterruptedException {
        Objects.requireNonNull(artifacts, "artifacts must not be null");
        Objects.requireNonNull(modelDir, "modelDir must not be null");
        BooleanSupplier cancelCheck = isCancelled != null ? isCancelled : () -> false;

        Files.createDirectories(modelDir);

        int totalFiles = artifacts.size();
        for (int i = 0; i < totalFiles; i++) {
            if (cancelCheck.getAsBoolean()) {
                throw new InterruptedException("Model download cancelled by user");
            }
            ModelRegistry.ModelArtifact artifact = artifacts.get(i);
            Path targetFile = modelDir.resolve(artifact.fileName());

            // Skip if already present and valid size
            if (Files.isRegularFile(targetFile) && Files.size(targetFile) >= artifact.minExpectedBytes()) {
                if (progressCallback != null) {
                    long existingSize = Files.size(targetFile);
                    progressCallback.accept(new DownloadProgress(
                            artifact.fileName(), i + 1, totalFiles, existingSize, existingSize,
                            null, null, 0.0));
                }
                continue;
            }

            downloadSingleFile(artifact, targetFile, i + 1, totalFiles, cancelCheck, progressCallback);
        }

        ModelRegistry.writeManifest(modelDir);
    }

    private void downloadSingleFile(
            ModelRegistry.ModelArtifact artifact,
            Path targetFile,
            int fileIndex,
            int totalFiles,
            BooleanSupplier cancelCheck,
            Consumer<DownloadProgress> progressCallback
    ) throws IOException, InterruptedException {
        ProbeResult probe = probeRemoteFile(artifact);
        if (chunkCount > 1
                && probe.supportsRanges()
                && probe.contentLength() >= multiChunkThresholdBytes) {
            try {
                downloadMultiChunkResumable(
                        artifact, targetFile, probe.contentLength(),
                        fileIndex, totalFiles, cancelCheck, progressCallback);
                return;
            } catch (RangeNotSupportedException ignored) {
                // Server advertised ranges on HEAD but rejected Range GET; fall back cleanly.
            }
        }

        downloadSingleStreamResumable(artifact, targetFile, fileIndex, totalFiles, cancelCheck, progressCallback);
    }

    private ProbeResult probeRemoteFile(ModelRegistry.ModelArtifact artifact) throws InterruptedException {
        try {
            HttpRequest headReq = HttpRequest.newBuilder()
                    .uri(URI.create(artifact.url()))
                    .header("User-Agent", USER_AGENT)
                    .method("HEAD", HttpRequest.BodyPublishers.noBody())
                    .timeout(Duration.ofSeconds(20))
                    .build();
            HttpResponse<Void> headResp = httpClient.send(headReq, HttpResponse.BodyHandlers.discarding());
            if (headResp.statusCode() >= 200 && headResp.statusCode() < 300) {
                long length = headResp.headers().firstValueAsLong("Content-Length").orElse(-1L);
                boolean acceptRanges = headResp.headers().firstValue("Accept-Ranges")
                        .map(v -> v.toLowerCase(java.util.Locale.ROOT).contains("bytes"))
                        .orElse(false);
                return new ProbeResult(length, acceptRanges && length > 0);
            }
        } catch (IOException ignored) {
            // Fall through to single-stream download which will report any real network error.
        }
        return new ProbeResult(-1L, false);
    }

    private void downloadMultiChunkResumable(
            ModelRegistry.ModelArtifact artifact,
            Path targetFile,
            long contentLength,
            int fileIndex,
            int totalFiles,
            BooleanSupplier cancelCheck,
            Consumer<DownloadProgress> progressCallback
    ) throws IOException, InterruptedException {
        int chunks = Math.min(chunkCount, (int) Math.min(Integer.MAX_VALUE, contentLength));
        long[] starts = new long[chunks];
        long[] ends = new long[chunks];
        long[] totals = new long[chunks];
        Path[] chunkFiles = new Path[chunks];
        AtomicLongArray chunkDownloaded = new AtomicLongArray(chunks);

        long baseSize = contentLength / chunks;
        long remainder = contentLength % chunks;
        long cursor = 0L;
        long initialTotalDownloaded = 0L;

        for (int i = 0; i < chunks; i++) {
            long len = baseSize + (i < remainder ? 1L : 0L);
            starts[i] = cursor;
            ends[i] = cursor + len - 1L;
            totals[i] = len;
            cursor += len;

            Path partFile = targetFile.resolveSibling(artifact.fileName() + ".part." + i);
            chunkFiles[i] = partFile;
            long existing = 0L;
            if (Files.isRegularFile(partFile)) {
                long size = Files.size(partFile);
                if (size > len) {
                    // Stale part file from a different remote size — reset this chunk cleanly.
                    Files.deleteIfExists(partFile);
                } else {
                    existing = size;
                }
            }
            chunkDownloaded.set(i, existing);
            initialTotalDownloaded += existing;
        }

        // Remove any leftover single-stream .part file if we're using multi-chunk parts.
        Files.deleteIfExists(targetFile.resolveSibling(artifact.fileName() + ".part"));

        AtomicLong totalDownloaded = new AtomicLong(initialTotalDownloaded);
        AtomicLong sessionBytes = new AtomicLong(0L);
        long startNanos = System.nanoTime();
        AtomicLong lastReportNanos = new AtomicLong(0L);
        AtomicBoolean abortFlag = new AtomicBoolean(false);

        Runnable reportProgress = () -> {
            if (progressCallback == null) {
                return;
            }
            long now = System.nanoTime();
            long prev = lastReportNanos.get();
            long dl = totalDownloaded.get();
            if (dl < contentLength && (now - prev) < PROGRESS_REPORT_INTERVAL_NANOS) {
                return;
            }
            if (!lastReportNanos.compareAndSet(prev, now) && dl < contentLength) {
                return;
            }
            long[] snapshot = new long[chunks];
            for (int i = 0; i < chunks; i++) {
                snapshot[i] = chunkDownloaded.get(i);
            }
            double elapsedSec = Math.max(0.05, (now - startNanos) / 1_000_000_000.0);
            double speed = sessionBytes.get() / elapsedSec;
            progressCallback.accept(new DownloadProgress(
                    artifact.fileName(), fileIndex, totalFiles,
                    dl, contentLength, snapshot, totals.clone(), speed));
        };

        // Report initial resumed state immediately
        reportProgress.run();

        ExecutorService pool = Executors.newFixedThreadPool(chunks, r -> {
            Thread t = new Thread(r, "zati-khoji-dl-chunk");
            t.setDaemon(true);
            return t;
        });

        List<Future<?>> futures = new ArrayList<>(chunks);
        try {
            for (int i = 0; i < chunks; i++) {
                final int idx = i;
                futures.add(pool.submit(() -> {
                    downloadChunkWithRetries(
                            artifact,
                            chunkFiles[idx],
                            starts[idx],
                            ends[idx],
                            totals[idx],
                            idx,
                            chunkDownloaded,
                            totalDownloaded,
                            sessionBytes,
                            () -> cancelCheck.getAsBoolean() || abortFlag.get(),
                            reportProgress
                    );
                    return null;
                }));
            }

            for (Future<?> f : futures) {
                try {
                    f.get();
                } catch (ExecutionException e) {
                    abortFlag.set(true);
                    cancelRemaining(futures);
                    Throwable cause = e.getCause();
                    if (cause instanceof InterruptedException ie) {
                        throw ie;
                    }
                    if (cause instanceof IOException ioe) {
                        throw ioe;
                    }
                    throw new IOException("Chunk download failed: " + cause.getMessage(), cause);
                } catch (InterruptedException e) {
                    abortFlag.set(true);
                    cancelRemaining(futures);
                    Thread.currentThread().interrupt();
                    throw e;
                }
            }
        } finally {
            pool.shutdownNow();
        }

        if (cancelCheck.getAsBoolean()) {
            throw new InterruptedException("Download cancelled");
        }

        // Merge chunks sequentially into final file
        Path mergedPart = targetFile.resolveSibling(artifact.fileName() + ".merged.part");
        long mergedBytes = 0L;
        try (OutputStream out = Files.newOutputStream(mergedPart,
                StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
            byte[] buffer = new byte[128 * 1024];
            for (Path chunkFile : chunkFiles) {
                try (InputStream in = Files.newInputStream(chunkFile)) {
                    int read;
                    while ((read = in.read(buffer)) != -1) {
                        out.write(buffer, 0, read);
                        mergedBytes += read;
                    }
                }
            }
        } catch (IOException e) {
            Files.deleteIfExists(mergedPart);
            throw e;
        }

        if (mergedBytes < artifact.minExpectedBytes() || mergedBytes != contentLength) {
            Files.deleteIfExists(mergedPart);
            throw new IOException("Assembled file " + artifact.fileName() + " size mismatch ("
                    + mergedBytes + " vs expected " + contentLength + " bytes).");
        }

        moveReplacing(mergedPart, targetFile);
        for (Path chunkFile : chunkFiles) {
            Files.deleteIfExists(chunkFile);
        }

        if (progressCallback != null) {
            long[] doneSnapshot = totals.clone();
            progressCallback.accept(new DownloadProgress(
                    artifact.fileName(), fileIndex, totalFiles,
                    mergedBytes, mergedBytes, doneSnapshot, totals.clone(), 0.0));
        }
    }

    private void downloadChunkWithRetries(
            ModelRegistry.ModelArtifact artifact,
            Path chunkFile,
            long rangeStart,
            long rangeEnd,
            long chunkLength,
            int chunkIndex,
            AtomicLongArray chunkDownloaded,
            AtomicLong totalDownloaded,
            AtomicLong sessionBytes,
            BooleanSupplier stopCheck,
            Runnable reportProgress
    ) throws IOException, InterruptedException {
        IOException lastError = null;
        for (int attempt = 1; attempt <= MAX_RETRIES_PER_CHUNK; attempt++) {
            if (stopCheck.getAsBoolean()) {
                throw new InterruptedException("Download cancelled");
            }
            long existing = chunkDownloaded.get(chunkIndex);
            if (existing >= chunkLength) {
                return;
            }
            long requestStart = rangeStart + existing;
            HttpRequest request = HttpRequest.newBuilder()
                    .uri(URI.create(artifact.url()))
                    .header("User-Agent", USER_AGENT)
                    .header("Range", "bytes=" + requestStart + "-" + rangeEnd)
                    .GET()
                    .build();

            try {
                HttpResponse<InputStream> response = httpClient.send(request, HttpResponse.BodyHandlers.ofInputStream());
                int status = response.statusCode();
                if (status == 200) {
                    closeQuietly(response.body());
                    throw new RangeNotSupportedException("Server returned HTTP 200 instead of 206 for Range request");
                }
                if (status == 416) {
                    closeQuietly(response.body());
                    // Reset this chunk file and retry from chunk start
                    Files.deleteIfExists(chunkFile);
                    totalDownloaded.addAndGet(-existing);
                    chunkDownloaded.set(chunkIndex, 0L);
                    continue;
                }
                if (status != 206) {
                    closeQuietly(response.body());
                    throw new IOException("Failed to download chunk " + (chunkIndex + 1) + " of "
                            + artifact.fileName() + " (HTTP " + status + ").");
                }

                long remaining = chunkLength - existing;
                try (InputStream in = response.body();
                     OutputStream out = Files.newOutputStream(chunkFile,
                             StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.APPEND)) {
                    byte[] buffer = new byte[64 * 1024];
                    int read;
                    while (remaining > 0 && (read = in.read(buffer, 0, (int) Math.min(buffer.length, remaining))) != -1) {
                        if (stopCheck.getAsBoolean()) {
                            throw new InterruptedException("Download cancelled");
                        }
                        out.write(buffer, 0, read);
                        remaining -= read;
                        chunkDownloaded.addAndGet(chunkIndex, read);
                        totalDownloaded.addAndGet(read);
                        sessionBytes.addAndGet(read);
                        reportProgress.run();
                    }
                }

                if (chunkDownloaded.get(chunkIndex) >= chunkLength) {
                    reportProgress.run();
                    return;
                }
                lastError = new IOException("Connection closed early on chunk " + (chunkIndex + 1)
                        + " of " + artifact.fileName() + " (resumable).");
            } catch (RangeNotSupportedException e) {
                throw e;
            } catch (IOException e) {
                lastError = e;
            }

            if (attempt < MAX_RETRIES_PER_CHUNK && !stopCheck.getAsBoolean()) {
                Thread.sleep(500L * attempt);
            }
        }
        throw lastError != null ? lastError
                : new IOException("Failed to download chunk " + (chunkIndex + 1) + " of " + artifact.fileName());
    }

    private void downloadSingleStreamResumable(
            ModelRegistry.ModelArtifact artifact,
            Path targetFile,
            int fileIndex,
            int totalFiles,
            BooleanSupplier cancelCheck,
            Consumer<DownloadProgress> progressCallback
    ) throws IOException, InterruptedException {
        Path partFile = targetFile.resolveSibling(artifact.fileName() + ".part");
        long existing = Files.isRegularFile(partFile) ? Files.size(partFile) : 0L;

        HttpRequest.Builder reqBuilder = HttpRequest.newBuilder()
                .uri(URI.create(artifact.url()))
                .header("User-Agent", USER_AGENT)
                .GET();
        if (existing > 0) {
            reqBuilder.header("Range", "bytes=" + existing + "-");
        }

        HttpResponse<InputStream> response = httpClient.send(reqBuilder.build(), HttpResponse.BodyHandlers.ofInputStream());
        if (response.statusCode() == 416 && existing > 0) {
            closeQuietly(response.body());
            Files.deleteIfExists(partFile);
            existing = 0L;
            HttpRequest freshReq = HttpRequest.newBuilder()
                    .uri(URI.create(artifact.url()))
                    .header("User-Agent", USER_AGENT)
                    .GET()
                    .build();
            response = httpClient.send(freshReq, HttpResponse.BodyHandlers.ofInputStream());
        }

        int status = response.statusCode();
        boolean resuming = (status == 206 && existing > 0);
        if (status != 200 && !resuming) {
            closeQuietly(response.body());
            throw new IOException("Failed to download " + artifact.fileName()
                    + " (HTTP " + status + "). Verify version compatibility or network connection.");
        }

        long responseLength = response.headers().firstValueAsLong("Content-Length").orElse(-1L);
        long totalBytes = resuming
                ? (responseLength > 0 ? existing + responseLength : -1L)
                : responseLength;
        long downloaded = resuming ? existing : 0L;
        long sessionBytes = 0L;
        long startNanos = System.nanoTime();
        long lastReportNanos = 0L;

        StandardOpenOption[] openOptions = resuming
                ? new StandardOpenOption[]{StandardOpenOption.CREATE, StandardOpenOption.WRITE, StandardOpenOption.APPEND}
                : new StandardOpenOption[]{StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE};

        try (InputStream in = response.body();
             OutputStream out = Files.newOutputStream(partFile, openOptions)) {
            byte[] buffer = new byte[64 * 1024];
            int read;
            while ((read = in.read(buffer)) != -1) {
                if (cancelCheck.getAsBoolean()) {
                    throw new InterruptedException("Download cancelled");
                }
                out.write(buffer, 0, read);
                downloaded += read;
                sessionBytes += read;
                long now = System.nanoTime();
                if (progressCallback != null
                        && (now - lastReportNanos >= PROGRESS_REPORT_INTERVAL_NANOS || downloaded == totalBytes)) {
                    lastReportNanos = now;
                    double elapsedSec = Math.max(0.05, (now - startNanos) / 1_000_000_000.0);
                    progressCallback.accept(new DownloadProgress(
                            artifact.fileName(), fileIndex, totalFiles,
                            downloaded, totalBytes, null, null, sessionBytes / elapsedSec));
                }
            }
        }
        // Note: on IOException or InterruptedException we intentionally keep partFile for resume!

        if (downloaded < artifact.minExpectedBytes()) {
            Files.deleteIfExists(partFile);
            throw new IOException("Downloaded file " + artifact.fileName() + " was smaller than expected ("
                    + downloaded + " bytes). The remote model version may have changed.");
        }

        moveReplacing(partFile, targetFile);
        if (progressCallback != null) {
            progressCallback.accept(new DownloadProgress(
                    artifact.fileName(), fileIndex, totalFiles, downloaded, downloaded, null, null, 0.0));
        }
    }

    private static void moveReplacing(Path source, Path target) throws IOException {
        try {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
            Files.move(source, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static void cancelRemaining(List<Future<?>> futures) {
        for (Future<?> f : futures) {
            f.cancel(true);
        }
    }

    private static void closeQuietly(InputStream in) {
        if (in != null) {
            try {
                in.close();
            } catch (IOException ignored) {
            }
        }
    }
}
