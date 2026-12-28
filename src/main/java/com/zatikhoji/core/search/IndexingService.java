package com.zatikhoji.core.search;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.embedding.EmbeddingService;
import com.zatikhoji.core.ingestion.ChangeDetector;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.DocumentProcessor;
import com.zatikhoji.core.ingestion.FileMetadata;
import com.zatikhoji.core.ingestion.FileScanner;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Coordinates scanning, fast-path change detection, document parsing/chunking,
 * embedding generation, Lucene persistence, and pruning of deleted files.
 */
public class IndexingService {

    private static final Logger LOGGER = LoggerFactory.getLogger(IndexingService.class);

    private final FileScanner fileScanner;
    private final ChangeDetector changeDetector;
    private final LuceneIndexService indexService;
    private final EmbeddingService embeddingService;

    public IndexingService(LuceneIndexService indexService, EmbeddingService embeddingService) {
        this(new FileScanner(), new ChangeDetector(), indexService, embeddingService);
    }

    public IndexingService(
            FileScanner fileScanner,
            ChangeDetector changeDetector,
            LuceneIndexService indexService,
            EmbeddingService embeddingService
    ) {
        this.fileScanner = Objects.requireNonNull(fileScanner, "fileScanner must not be null");
        this.changeDetector = Objects.requireNonNull(changeDetector, "changeDetector must not be null");
        this.indexService = Objects.requireNonNull(indexService, "indexService must not be null");
        this.embeddingService = Objects.requireNonNull(embeddingService, "embeddingService must not be null");
    }

    /**
     * Scans and incrementally indexes all supported files under {@code rootPath},
     * pruning any previously indexed files that no longer exist on disk.
     */
    public IndexingProgress indexRoot(
            Path rootPath,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<IndexingProgress> progressCallback
    ) throws IOException {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(config, "config must not be null");

        BooleanSupplier cancelCheck = isCancelled != null ? isCancelled : () -> false;
        Path normalizedRoot = rootPath.toAbsolutePath().normalize();

        List<FileMetadata> discoveredFiles = fileScanner.scan(normalizedRoot, config, cancelCheck);
        int totalFiles = discoveredFiles.size();
        DocumentProcessor documentProcessor = new DocumentProcessor(config);

        int filesScanned = 0;
        int filesIndexed = 0;
        int filesSkipped = 0;
        Path lastFile = null;

        if (progressCallback != null && !cancelCheck.getAsBoolean()) {
            Path firstFile = totalFiles > 0 ? discoveredFiles.get(0).filePath() : null;
            progressCallback.accept(new IndexingProgress(totalFiles, 0, 0, 0, firstFile));
        }

        for (FileMetadata scannedFile : discoveredFiles) {
            if (cancelCheck.getAsBoolean()) {
                LOGGER.info("Indexing cancelled for root {} after {} files", normalizedRoot, filesScanned);
                break;
            }

            lastFile = scannedFile.filePath();
            if (progressCallback != null) {
                progressCallback.accept(new IndexingProgress(
                        totalFiles, filesScanned, filesIndexed, filesSkipped, lastFile));
            }

            try {
                Optional<FileMetadata> previous = indexService.getIndexedFileMetadata(scannedFile.filePath());
                ChangeDetector.Decision decision = changeDetector.evaluate(scannedFile, previous);

                if (!decision.needsIndexing()) {
                    filesSkipped++;
                } else {
                    List<DocumentChunk> chunks = documentProcessor.process(decision.metadata());
                    indexService.deleteFile(scannedFile.filePath());
                    if (!chunks.isEmpty()) {
                        indexService.indexChunks(chunks, embeddingService);
                        filesIndexed++;
                    } else {
                        filesSkipped++;
                    }
                }
            } catch (IOException | RuntimeException e) {
                LOGGER.warn("Skipping file {} due to indexing error: {}", scannedFile.filePath(), e.getMessage());
                filesSkipped++;
            }

            filesScanned++;
            if (progressCallback != null) {
                progressCallback.accept(new IndexingProgress(
                        totalFiles, filesScanned, filesIndexed, filesSkipped, lastFile));
            }
        }

        if (!cancelCheck.getAsBoolean()) {
            pruneDeletedFiles(normalizedRoot);
        }

        indexService.commit();
        return new IndexingProgress(totalFiles, filesScanned, filesIndexed, filesSkipped, lastFile);
    }

    /**
     * Removes Lucene entries for any indexed files under {@code rootPath} that no longer exist on disk.
     *
     * @return number of deleted files pruned from the index
     */
    public int pruneDeletedFiles(Path rootPath) throws IOException {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Path normalizedRoot = rootPath.toAbsolutePath().normalize();

        Set<Path> indexedPaths = indexService.getIndexedFilePathsForRoot(normalizedRoot);
        int prunedCount = 0;

        for (Path indexedPath : indexedPaths) {
            if (!Files.exists(indexedPath)) {
                LOGGER.debug("Pruning deleted file from index: {}", indexedPath);
                indexService.deleteFile(indexedPath);
                prunedCount++;
            }
        }

        if (prunedCount > 0) {
            indexService.commit();
        }
        return prunedCount;
    }
}
