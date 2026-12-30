package com.zatikhoji.core.ingestion;

import com.zatikhoji.core.config.IngestionConfig;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.FileVisitOption;
import java.nio.file.FileVisitResult;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.SimpleFileVisitor;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.EnumSet;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Safe directory and whole-drive file scanner backed by {@link Files#walkFileTree}.
 * Never follows symbolic links by default, skips excluded directories, filters by
 * extension and max size, handles unreadable paths gracefully, and supports cancellation.
 */
public class FileScanner {

    private static final Logger LOGGER = LoggerFactory.getLogger(FileScanner.class);
    private static final long SCAN_PROGRESS_INTERVAL_NANOS = 150_000_000L; // 150 ms

    public record SkippedOversizedFile(Path filePath, long fileSizeBytes, long maxAllowedBytes) {
    }

    public record ScanResult(List<FileMetadata> files, List<SkippedOversizedFile> skippedOversized) {
    }

    public record ScanProgress(int directoriesVisited, int filesFound, int oversizedSkipped, Path currentDirectory) {
    }

    public List<FileMetadata> scan(Path rootPath, IngestionConfig config) throws IOException {
        return scan(rootPath, config, () -> false);
    }

    public List<FileMetadata> scan(Path rootPath, IngestionConfig config, BooleanSupplier isCancelled)
            throws IOException {
        return scanWithDetails(rootPath, config, isCancelled, null).files();
    }

    public ScanResult scanWithDetails(Path rootPath, IngestionConfig config, BooleanSupplier isCancelled)
            throws IOException {
        return scanWithDetails(rootPath, config, isCancelled, null);
    }

    public ScanResult scanWithDetails(
            Path rootPath,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<ScanProgress> scanProgressCallback
    ) throws IOException {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(config, "config must not be null");
        Objects.requireNonNull(isCancelled, "isCancelled must not be null");

        Path normalizedRoot = rootPath.toAbsolutePath().normalize();
        if (!Files.exists(normalizedRoot)) {
            throw new IOException("Root path does not exist: " + normalizedRoot);
        }

        List<FileMetadata> discovered = new ArrayList<>();
        List<SkippedOversizedFile> skippedOversized = new ArrayList<>();
        AtomicInteger dirsVisited = new AtomicInteger(0);
        AtomicLong lastReportNanos = new AtomicLong(0L);

        Files.walkFileTree(
                normalizedRoot,
                EnumSet.noneOf(FileVisitOption.class),
                Integer.MAX_VALUE,
                new SimpleFileVisitor<>() {
                    @Override
                    public FileVisitResult preVisitDirectory(Path dir, BasicFileAttributes attrs) {
                        if (isCancelled.getAsBoolean()) {
                            return FileVisitResult.TERMINATE;
                        }
                        if (!dir.equals(normalizedRoot) && dir.getFileName() != null) {
                            String dirName = dir.getFileName().toString();
                            if (config.isDirectoryExcluded(dirName)) {
                                LOGGER.debug("Skipping excluded directory: {}", dir);
                                return FileVisitResult.SKIP_SUBTREE;
                            }
                        }
                        int dirs = dirsVisited.incrementAndGet();
                        if (scanProgressCallback != null) {
                            long now = System.nanoTime();
                            if (now - lastReportNanos.get() >= SCAN_PROGRESS_INTERVAL_NANOS) {
                                lastReportNanos.set(now);
                                scanProgressCallback.accept(new ScanProgress(
                                        dirs, discovered.size(), skippedOversized.size(), dir));
                            }
                        }
                        return FileVisitResult.CONTINUE;
                    }

                    @Override
                    public FileVisitResult visitFile(Path file, BasicFileAttributes attrs) {
                        if (isCancelled.getAsBoolean()) {
                            return FileVisitResult.TERMINATE;
                        }
                        if (!attrs.isRegularFile() || attrs.isSymbolicLink()) {
                            return FileVisitResult.CONTINUE;
                        }
                        Path fileName = file.getFileName();
                        if (fileName == null || !config.isExtensionSupported(fileName.toString())) {
                            return FileVisitResult.CONTINUE;
                        }
                        long maxAllowed = config.maxFileSizeFor(fileName.toString());
                        if (attrs.size() > maxAllowed) {
                            LOGGER.info("Skipping oversized file ({} bytes > {} byte limit): {}",
                                    attrs.size(), maxAllowed, file);
                            skippedOversized.add(new SkippedOversizedFile(
                                    file.toAbsolutePath().normalize(), attrs.size(), maxAllowed));
                            return FileVisitResult.CONTINUE;
                        }

                        discovered.add(new FileMetadata(
                                file.toAbsolutePath().normalize(),
                                normalizedRoot,
                                attrs.size(),
                                attrs.lastModifiedTime().toMillis(),
                                null
                        ));
                        return FileVisitResult.CONTINUE;
                    }

                    @Override
                    public FileVisitResult visitFileFailed(Path file, IOException exc) {
                        if (isCancelled.getAsBoolean()) {
                            return FileVisitResult.TERMINATE;
                        }
                        LOGGER.warn("Skipping unreadable path {}: {}", file, exc.getMessage());
                        return FileVisitResult.CONTINUE;
                    }

                    @Override
                    public FileVisitResult postVisitDirectory(Path dir, IOException exc) {
                        if (isCancelled.getAsBoolean()) {
                            return FileVisitResult.TERMINATE;
                        }
                        if (exc != null) {
                            LOGGER.warn("Error finishing directory {}: {}", dir, exc.getMessage());
                        }
                        return FileVisitResult.CONTINUE;
                    }
                }
        );

        if (scanProgressCallback != null && !isCancelled.getAsBoolean()) {
            scanProgressCallback.accept(new ScanProgress(
                    dirsVisited.get(), discovered.size(), skippedOversized.size(), normalizedRoot));
        }

        return new ScanResult(List.copyOf(discovered), List.copyOf(skippedOversized));
    }
}
