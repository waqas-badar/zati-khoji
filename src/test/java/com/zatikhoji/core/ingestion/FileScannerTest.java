package com.zatikhoji.core.ingestion;

import com.zatikhoji.core.config.IngestionConfig;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Set;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.stream.Collectors;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class FileScannerTest {

    private final FileScanner scanner = new FileScanner();

    @Test
    void discoversAllowedFilesAndSkipsDisallowedOversizedAndExcludedDirs(@TempDir Path tempDir)
            throws IOException {
        // Allowed files
        Path notesTxt = Files.writeString(tempDir.resolve("notes.txt"), "hello world");
        Path docsDir = Files.createDirectories(tempDir.resolve("docs"));
        Path readmeMd = Files.writeString(docsDir.resolve("README.MD"), "# Title\nContent");

        // Disallowed extensions
        Files.writeString(tempDir.resolve("archive.zip"), "binary-ish");
        Files.writeString(tempDir.resolve("app.exe"), "binary-ish");

        // Oversized file (limit below will be 64 bytes)
        Files.writeString(tempDir.resolve("large.txt"), "x".repeat(128));

        // Excluded directories (including case-insensitive match)
        Path nodeModules = Files.createDirectories(tempDir.resolve("node_modules"));
        Files.writeString(nodeModules.resolve("ignored.txt"), "should not be scanned");

        Path gitDir = Files.createDirectories(tempDir.resolve(".git"));
        Files.writeString(gitDir.resolve("config.txt"), "should not be scanned");

        Path upperCaseBuild = Files.createDirectories(tempDir.resolve("TARGET"));
        Files.writeString(upperCaseBuild.resolve("output.md"), "should not be scanned");

        IngestionConfig config = new IngestionConfig(
                IngestionConfig.DEFAULT_SUPPORTED_EXTENSIONS,
                64L,
                IngestionConfig.DEFAULT_CHUNK_SIZE,
                IngestionConfig.DEFAULT_CHUNK_OVERLAP,
                IngestionConfig.DEFAULT_EXCLUDED_DIRECTORY_NAMES
        );

        List<FileMetadata> results = scanner.scan(tempDir, config);
        Set<Path> discoveredPaths = results.stream()
                .map(FileMetadata::filePath)
                .collect(Collectors.toSet());

        assertEquals(Set.of(notesTxt.toAbsolutePath().normalize(), readmeMd.toAbsolutePath().normalize()),
                discoveredPaths);
        assertTrue(results.stream().allMatch(m -> m.rootPath().equals(tempDir.toAbsolutePath().normalize())));
    }

    @Test
    void stopsScanningWhenCancelled(@TempDir Path tempDir) throws IOException {
        for (int i = 0; i < 10; i++) {
            Files.writeString(tempDir.resolve("file-" + i + ".txt"), "sample content " + i);
        }

        AtomicBoolean immediatelyCancelled = new AtomicBoolean(true);
        List<FileMetadata> cancelledBeforeStart = scanner.scan(
                tempDir,
                IngestionConfig.defaults(),
                immediatelyCancelled::get
        );
        assertTrue(cancelledBeforeStart.isEmpty(), "Pre-cancelled scan should return no files");

        AtomicInteger checks = new AtomicInteger(0);
        List<FileMetadata> cancelledMidScan = scanner.scan(
                tempDir,
                IngestionConfig.defaults(),
                () -> checks.incrementAndGet() > 3
        );
        assertTrue(cancelledMidScan.size() < 10, "Mid-scan cancellation should stop before visiting all files");
    }
}
