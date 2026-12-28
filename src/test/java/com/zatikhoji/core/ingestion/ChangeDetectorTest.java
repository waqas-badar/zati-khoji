package com.zatikhoji.core.ingestion;

import com.zatikhoji.util.FileHashUtil;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.util.Optional;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

class ChangeDetectorTest {

    @Test
    void skipsWithoutHashingWhenSizeAndTimestampMatch(@TempDir Path tempDir) throws IOException {
        Path file = Files.writeString(tempDir.resolve("doc.txt"), "unchanged content");
        long size = Files.size(file);
        long lastModified = Files.getLastModifiedTime(file).toMillis();
        String originalHash = FileHashUtil.sha256(file);

        FileMetadata scanned = new FileMetadata(file, tempDir, size, lastModified, null);
        FileMetadata previous = new FileMetadata(file, tempDir, size, lastModified, originalHash);

        AtomicInteger hashInvocations = new AtomicInteger(0);
        ChangeDetector detector = new ChangeDetector(path -> {
            hashInvocations.incrementAndGet();
            return FileHashUtil.sha256(path);
        });

        ChangeDetector.Decision decision = detector.evaluate(scanned, Optional.of(previous));

        assertFalse(decision.needsIndexing());
        assertEquals(ChangeDetector.Status.SKIP_UNCHANGED_METADATA, decision.status());
        assertEquals(0, hashInvocations.get(), "Fast-path must not compute SHA-256");
    }

    @Test
    void detectsContentChangeViaSha256(@TempDir Path tempDir) throws IOException {
        Path file = Files.writeString(tempDir.resolve("doc.txt"), "version one");
        long originalSize = Files.size(file);
        long originalModified = Files.getLastModifiedTime(file).toMillis();
        String originalHash = FileHashUtil.sha256(file);
        FileMetadata previous = new FileMetadata(file, tempDir, originalSize, originalModified, originalHash);

        // Overwrite with same length but different content and bumped timestamp
        Files.writeString(file, "version two");
        long newModified = originalModified + 5_000L;
        Files.setLastModifiedTime(file, FileTime.fromMillis(newModified));
        FileMetadata scanned = new FileMetadata(file, tempDir, Files.size(file), newModified, null);

        ChangeDetector detector = new ChangeDetector();
        ChangeDetector.Decision decision = detector.evaluate(scanned, Optional.of(previous));

        assertTrue(decision.needsIndexing());
        assertEquals(ChangeDetector.Status.NEEDS_INDEXING, decision.status());
        assertNotNull(decision.metadata().sha256Hash());
        assertNotEquals(originalHash, decision.metadata().sha256Hash());
    }

    @Test
    void skipsWhenTimestampChangesButContentHashMatches(@TempDir Path tempDir) throws IOException {
        Path file = Files.writeString(tempDir.resolve("touched.txt"), "same exact content");
        long size = Files.size(file);
        long originalModified = Files.getLastModifiedTime(file).toMillis();
        String originalHash = FileHashUtil.sha256(file);
        FileMetadata previous = new FileMetadata(file, tempDir, size, originalModified, originalHash);

        // Touch timestamp without changing bytes
        long newModified = originalModified + 10_000L;
        Files.setLastModifiedTime(file, FileTime.fromMillis(newModified));
        FileMetadata scanned = new FileMetadata(file, tempDir, size, newModified, null);

        ChangeDetector detector = new ChangeDetector();
        ChangeDetector.Decision decision = detector.evaluate(scanned, Optional.of(previous));

        assertFalse(decision.needsIndexing());
        assertEquals(ChangeDetector.Status.SKIP_UNCHANGED_CONTENT, decision.status());
        assertEquals(originalHash, decision.metadata().sha256Hash());
    }

    @Test
    void marksNewFileAsNeedingIndexingWithHash(@TempDir Path tempDir) throws IOException {
        Path file = Files.writeString(tempDir.resolve("new.md"), "# New File");
        FileMetadata scanned = new FileMetadata(
                file,
                tempDir,
                Files.size(file),
                Files.getLastModifiedTime(file).toMillis(),
                null
        );

        ChangeDetector detector = new ChangeDetector();
        ChangeDetector.Decision decision = detector.evaluate(scanned, Optional.empty());

        assertTrue(decision.needsIndexing());
        assertEquals(ChangeDetector.Status.NEEDS_INDEXING, decision.status());
        assertEquals(FileHashUtil.sha256(file), decision.metadata().sha256Hash());
    }
}
