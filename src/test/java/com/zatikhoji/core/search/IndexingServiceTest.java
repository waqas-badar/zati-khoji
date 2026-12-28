package com.zatikhoji.core.search;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.embedding.EmbeddingService;
import com.zatikhoji.core.embedding.TestEmbeddingService;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.FileTime;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class IndexingServiceTest {

    private static EmbeddingService embeddingService;

    @BeforeAll
    static void initEmbeddingModel() {
        embeddingService = new TestEmbeddingService();
    }

    @Test
    void indexesIncrementallySkipsUnchangedReindexesModifiedAndPrunesDeleted(@TempDir Path tempDir)
            throws IOException {
        Path docsDir = Files.createDirectories(tempDir.resolve("docs"));
        Path indexDir = tempDir.resolve("index");

        Path fileA = Files.writeString(docsDir.resolve("notes.txt"),
                "Zati Khoji indexes local text notes for instant private semantic search.");
        Path fileB = Files.writeString(docsDir.resolve("guide.md"),
                "# User Guide\n\nUse hybrid mode to combine keyword precision with semantic recall.");

        IngestionConfig config = IngestionConfig.defaults();

        try (LuceneIndexService luceneService = new LuceneIndexService(indexDir)) {
            IndexingService indexingService = new IndexingService(luceneService, embeddingService);

            // 1. Initial indexing run
            List<IndexingProgress> progressUpdates = new ArrayList<>();
            IndexingProgress firstRun = indexingService.indexRoot(
                    docsDir, config, () -> false, progressUpdates::add);

            assertEquals(2, firstRun.totalFiles());
            assertEquals(2, firstRun.filesScanned());
            assertEquals(2, firstRun.filesIndexed());
            assertEquals(0, firstRun.filesSkipped());
            assertEquals(1.0, firstRun.fractionComplete());
            assertFalse(progressUpdates.isEmpty());

            // 2. Second run with no changes — both files skipped via ChangeDetector fast path
            IndexingProgress secondRun = indexingService.indexRoot(docsDir, config, () -> false, null);

            assertEquals(2, secondRun.filesScanned());
            assertEquals(0, secondRun.filesIndexed());
            assertEquals(2, secondRun.filesSkipped());

            // 3. Modify only fileA — only fileA should be re-indexed
            Files.writeString(fileA,
                    "Updated notes about quantum computing and cryogenic superconducting qubits.");
            long bumpedTime = Files.getLastModifiedTime(fileA).toMillis() + 5_000L;
            Files.setLastModifiedTime(fileA, FileTime.fromMillis(bumpedTime));

            IndexingProgress thirdRun = indexingService.indexRoot(docsDir, config, () -> false, null);

            assertEquals(2, thirdRun.filesScanned());
            assertEquals(1, thirdRun.filesIndexed());
            assertEquals(1, thirdRun.filesSkipped());

            List<SearchResult> updatedHits = luceneService.search(
                    "superconducting qubits", 3, SearchMode.HYBRID, embeddingService);
            assertFalse(updatedHits.isEmpty());
            assertEquals(fileA.toAbsolutePath().normalize(), updatedHits.get(0).filePath());

            // 4. Delete fileB from disk and verify pruning removes it from index
            Files.delete(fileB);
            int pruned = indexingService.pruneDeletedFiles(docsDir);
            assertEquals(1, pruned);
            assertTrue(luceneService.getIndexedFileMetadata(fileB).isEmpty());
            assertTrue(luceneService.getIndexedFileMetadata(fileA).isPresent());
        }
    }
}
