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
import java.util.function.BooleanSupplier;

/**
 * Safe directory and whole-drive file scanner backed by {@link Files#walkFileTree}.
 * Never follows symbolic links by default, skips excluded directories, filters by
 * extension and max size, handles unreadable paths gracefully, and supports cancellation.
 */
public class FileScanner {

    private static final Logger LOGGER = LoggerFactory.getLogger(FileScanner.class);

    public List<FileMetadata> scan(Path rootPath, IngestionConfig config) throws IOException {
        return scan(rootPath, config, () -> false);
    }

    public List<FileMetadata> scan(Path rootPath, IngestionConfig config, BooleanSupplier isCancelled)
            throws IOException {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(config, "config must not be null");
        Objects.requireNonNull(isCancelled, "isCancelled must not be null");

        Path normalizedRoot = rootPath.toAbsolutePath().normalize();
        if (!Files.exists(normalizedRoot)) {
            throw new IOException("Root path does not exist: " + normalizedRoot);
        }

        List<FileMetadata> discovered = new ArrayList<>();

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
                        if (attrs.size() > config.maxFileSizeFor(fileName.toString())) {
                            LOGGER.debug("Skipping oversized file ({} bytes): {}", attrs.size(), file);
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

        return discovered;
    }
}
