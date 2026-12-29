package com.zatikhoji.core.setup;

import com.sun.net.httpserver.HttpExchange;
import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Random;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertArrayEquals;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ModelDownloadServiceTest {

    @Test
    void downloadsLargeFileInFourParallelChunksAndVerifiesIntegrity(@TempDir Path tempDir) throws Exception {
        byte[] payload = randomBytes(128 * 1024); // 128 KB
        AtomicInteger rangeRequests = new AtomicInteger();

        HttpServer server = startRangeServer("/model.bin", payload, true, rangeRequests);
        try {
            String url = "http://127.0.0.1:" + server.getAddress().getPort() + "/model.bin";
            ModelRegistry.ModelArtifact artifact = new ModelRegistry.ModelArtifact(
                    "model.bin", url, payload.length, ModelRegistry.ModalityGroup.TEXT);

            ModelDownloadService service = new ModelDownloadService(4, 16 * 1024);
            AtomicBoolean sawMultiChunkProgress = new AtomicBoolean(false);

            service.downloadArtifacts(List.of(artifact), tempDir, () -> false, progress -> {
                if (progress.isMultiChunk() && progress.chunkTotals().length == 4) {
                    sawMultiChunkProgress.set(true);
                }
            });

            Path downloaded = tempDir.resolve("model.bin");
            assertTrue(Files.isRegularFile(downloaded));
            assertArrayEquals(payload, Files.readAllBytes(downloaded));
            assertTrue(sawMultiChunkProgress.get(), "Expected multi-chunk progress updates");
            assertEquals(4, rangeRequests.get(), "Expected 4 parallel range requests");

            // All .part.* files should be cleaned up
            for (int i = 0; i < 4; i++) {
                assertFalse(Files.exists(tempDir.resolve("model.bin.part." + i)));
            }
        } finally {
            server.stop(0);
        }
    }

    @Test
    void resumesInterruptedMultiChunkDownloadFromExistingPartFiles(@TempDir Path tempDir) throws Exception {
        byte[] payload = randomBytes(100 * 1024); // 100 KB -> 4 chunks of 25 KB
        AtomicInteger rangeRequests = new AtomicInteger();

        // Pre-populate chunk 0 completely (25 KB) and chunk 1 halfway (10 KB)
        int chunkSize = payload.length / 4;
        byte[] chunk0 = new byte[chunkSize];
        System.arraycopy(payload, 0, chunk0, 0, chunkSize);
        Files.write(tempDir.resolve("resume.bin.part.0"), chunk0);

        byte[] chunk1Partial = new byte[10 * 1024];
        System.arraycopy(payload, chunkSize, chunk1Partial, 0, chunk1Partial.length);
        Files.write(tempDir.resolve("resume.bin.part.1"), chunk1Partial);

        HttpServer server = startRangeServer("/resume.bin", payload, true, rangeRequests);
        try {
            String url = "http://127.0.0.1:" + server.getAddress().getPort() + "/resume.bin";
            ModelRegistry.ModelArtifact artifact = new ModelRegistry.ModelArtifact(
                    "resume.bin", url, payload.length, ModelRegistry.ModalityGroup.TEXT);

            ModelDownloadService service = new ModelDownloadService(4, 16 * 1024);
            service.downloadArtifacts(List.of(artifact), tempDir, () -> false, null);

            Path downloaded = tempDir.resolve("resume.bin");
            assertTrue(Files.isRegularFile(downloaded));
            assertArrayEquals(payload, Files.readAllBytes(downloaded));
            // Chunk 0 was already complete, so only chunks 1, 2, and 3 should have sent Range GETs
            assertEquals(3, rangeRequests.get(), "Completed chunk 0 should have been skipped on resume");
        } finally {
            server.stop(0);
        }
    }

    @Test
    void fallsBackToSingleStreamWhenServerDoesNotSupportRanges(@TempDir Path tempDir) throws Exception {
        byte[] payload = randomBytes(48 * 1024);
        AtomicInteger rangeRequests = new AtomicInteger();

        HttpServer server = startRangeServer("/noranges.bin", payload, false, rangeRequests);
        try {
            String url = "http://127.0.0.1:" + server.getAddress().getPort() + "/noranges.bin";
            ModelRegistry.ModelArtifact artifact = new ModelRegistry.ModelArtifact(
                    "noranges.bin", url, payload.length, ModelRegistry.ModalityGroup.TEXT);

            ModelDownloadService service = new ModelDownloadService(4, 16 * 1024);
            service.downloadArtifacts(List.of(artifact), tempDir, () -> false, null);

            assertArrayEquals(payload, Files.readAllBytes(tempDir.resolve("noranges.bin")));
            assertEquals(0, rangeRequests.get());
        } finally {
            server.stop(0);
        }
    }

    private static HttpServer startRangeServer(
            String path, byte[] payload, boolean supportRanges, AtomicInteger rangeRequestCounter
    ) throws IOException {
        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.setExecutor(Executors.newFixedThreadPool(8));
        server.createContext(path, exchange -> handleExchange(exchange, payload, supportRanges, rangeRequestCounter));
        server.start();
        return server;
    }

    private static void handleExchange(
            HttpExchange exchange, byte[] payload, boolean supportRanges, AtomicInteger rangeRequestCounter
    ) throws IOException {
        try (exchange) {
            if ("HEAD".equalsIgnoreCase(exchange.getRequestMethod())) {
                exchange.getResponseHeaders().set("Content-Length", String.valueOf(payload.length));
                if (supportRanges) {
                    exchange.getResponseHeaders().set("Accept-Ranges", "bytes");
                }
                exchange.sendResponseHeaders(200, -1);
                return;
            }

            String rangeHeader = exchange.getRequestHeaders().getFirst("Range");
            if (supportRanges && rangeHeader != null && rangeHeader.startsWith("bytes=")) {
                rangeRequestCounter.incrementAndGet();
                String spec = rangeHeader.substring("bytes=".length());
                String[] bounds = spec.split("-", -1);
                int start = Integer.parseInt(bounds[0]);
                int end = bounds[1].isEmpty() ? payload.length - 1 : Math.min(payload.length - 1, Integer.parseInt(bounds[1]));
                int len = end - start + 1;
                exchange.getResponseHeaders().set("Accept-Ranges", "bytes");
                exchange.getResponseHeaders().set("Content-Range",
                        "bytes " + start + "-" + end + "/" + payload.length);
                exchange.sendResponseHeaders(206, len);
                try (OutputStream out = exchange.getResponseBody()) {
                    out.write(payload, start, len);
                }
                return;
            }

            exchange.sendResponseHeaders(200, payload.length);
            try (OutputStream out = exchange.getResponseBody()) {
                out.write(payload);
            }
        }
    }

    private static byte[] randomBytes(int size) {
        byte[] data = new byte[size];
        new Random(42L).nextBytes(data);
        return data;
    }
}
