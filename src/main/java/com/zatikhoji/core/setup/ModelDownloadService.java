package com.zatikhoji.core.setup;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.time.Duration;
import java.util.List;
import java.util.Objects;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Downloads version-pinned EmbeddingGemma 2 ONNX artifacts using Java's built-in {@link HttpClient}
 * with atomic {@code .part} file writes, size validation, and cancellation support.
 */
public class ModelDownloadService {

    public record DownloadProgress(
            String fileName,
            int fileIndex,
            int totalFiles,
            long bytesDownloaded,
            long totalBytes
    ) {
        public double fraction() {
            if (totalBytes <= 0) {
                return -1.0;
            }
            return Math.min(1.0, (double) bytesDownloaded / totalBytes);
        }
    }

    private final HttpClient httpClient;

    public ModelDownloadService() {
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
                            artifact.fileName(), i + 1, totalFiles, existingSize, existingSize));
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
        HttpRequest request = HttpRequest.newBuilder()
                .uri(URI.create(artifact.url()))
                .header("User-Agent", "Zati-Khoji/0.1.0")
                .GET()
                .build();

        HttpResponse<InputStream> response = httpClient.send(request, HttpResponse.BodyHandlers.ofInputStream());
        if (response.statusCode() != 200) {
            throw new IOException("Failed to download " + artifact.fileName()
                    + " (HTTP " + response.statusCode() + "). Verify version compatibility or network connection.");
        }

        long contentLength = response.headers().firstValueAsLong("Content-Length").orElse(-1L);
        Path partFile = targetFile.resolveSibling(artifact.fileName() + ".part");
        long downloaded = 0L;
        long lastReported = 0L;

        try (InputStream in = response.body();
             OutputStream out = Files.newOutputStream(partFile)) {
            byte[] buffer = new byte[64 * 1024];
            int read;
            while ((read = in.read(buffer)) != -1) {
                if (cancelCheck.getAsBoolean()) {
                    throw new InterruptedException("Download cancelled");
                }
                out.write(buffer, 0, read);
                downloaded += read;
                if (progressCallback != null && (downloaded - lastReported >= 256 * 1024 || downloaded == contentLength)) {
                    lastReported = downloaded;
                    progressCallback.accept(new DownloadProgress(
                            artifact.fileName(), fileIndex, totalFiles, downloaded, contentLength));
                }
            }
        } catch (IOException | InterruptedException e) {
            Files.deleteIfExists(partFile);
            throw e;
        }

        if (downloaded < artifact.minExpectedBytes()) {
            Files.deleteIfExists(partFile);
            throw new IOException("Downloaded file " + artifact.fileName() + " was smaller than expected ("
                    + downloaded + " bytes). The remote model version may have changed.");
        }

        Files.move(partFile, targetFile, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        if (progressCallback != null) {
            progressCallback.accept(new DownloadProgress(
                    artifact.fileName(), fileIndex, totalFiles, downloaded, downloaded));
        }
    }
}
