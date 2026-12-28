package com.zatikhoji.core.ingestion;

import com.zatikhoji.util.FileHashUtil;

import java.io.IOException;
import java.nio.file.Path;
import java.util.Objects;
import java.util.Optional;

/**
 * Fast-path incremental change detector for scanned files.
 * Avoids computing SHA-256 when both file size and last-modified timestamp are unchanged.
 */
public class ChangeDetector {

    @FunctionalInterface
    public interface FileHasher {
        String hash(Path file) throws IOException;
    }

    public enum Status {
        SKIP_UNCHANGED_METADATA,
        SKIP_UNCHANGED_CONTENT,
        NEEDS_INDEXING
    }

    public record Decision(Status status, FileMetadata metadata) {
        public Decision {
            Objects.requireNonNull(status, "status must not be null");
            Objects.requireNonNull(metadata, "metadata must not be null");
        }

        public boolean needsIndexing() {
            return status == Status.NEEDS_INDEXING;
        }
    }

    private final FileHasher fileHasher;

    public ChangeDetector() {
        this(FileHashUtil::sha256);
    }

    public ChangeDetector(FileHasher fileHasher) {
        this.fileHasher = Objects.requireNonNull(fileHasher, "fileHasher must not be null");
    }

    /**
     * Evaluates whether {@code scannedFile} requires (re)indexing relative to an optional
     * previously indexed {@link FileMetadata} record.
     */
    public Decision evaluate(FileMetadata scannedFile, Optional<FileMetadata> previouslyIndexed)
            throws IOException {
        Objects.requireNonNull(scannedFile, "scannedFile must not be null");
        Objects.requireNonNull(previouslyIndexed, "previouslyIndexed must not be null");

        if (previouslyIndexed.isPresent()) {
            FileMetadata previous = previouslyIndexed.get();
            if (previous.fileSize() == scannedFile.fileSize()
                    && previous.lastModifiedMillis() == scannedFile.lastModifiedMillis()) {
                return new Decision(Status.SKIP_UNCHANGED_METADATA, previous);
            }

            String currentHash = fileHasher.hash(scannedFile.filePath());
            FileMetadata updatedMetadata = scannedFile.withSha256Hash(currentHash);
            if (Objects.equals(currentHash, previous.sha256Hash())) {
                return new Decision(Status.SKIP_UNCHANGED_CONTENT, updatedMetadata);
            }
            return new Decision(Status.NEEDS_INDEXING, updatedMetadata);
        }

        String currentHash = fileHasher.hash(scannedFile.filePath());
        return new Decision(Status.NEEDS_INDEXING, scannedFile.withSha256Hash(currentHash));
    }
}
