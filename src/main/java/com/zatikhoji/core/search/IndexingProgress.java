package com.zatikhoji.core.search;

import com.zatikhoji.core.ingestion.FileScanner;

import java.nio.file.Path;
import java.util.List;

/**
 * Progress snapshot emitted during an indexing run, including optional chunk/page/timestamp
 * detail and any Office/Image files skipped due to memory-safety size limits.
 */
public record IndexingProgress(
        int totalFiles,
        int filesScanned,
        int filesIndexed,
        int filesSkipped,
        Path currentFile,
        String currentDetail,
        List<FileScanner.SkippedOversizedFile> skippedOversized
) {
    public IndexingProgress {
        skippedOversized = skippedOversized != null ? List.copyOf(skippedOversized) : List.of();
    }

    public IndexingProgress(
            int totalFiles,
            int filesScanned,
            int filesIndexed,
            int filesSkipped,
            Path currentFile
    ) {
        this(totalFiles, filesScanned, filesIndexed, filesSkipped, currentFile, null, List.of());
    }

    public double fractionComplete() {
        if (totalFiles <= 0) {
            return 1.0;
        }
        return Math.min(1.0, Math.max(0.0, (double) filesScanned / totalFiles));
    }
}
