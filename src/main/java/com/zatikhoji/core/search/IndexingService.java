package com.zatikhoji.core.search;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.embedding.EmbeddingService;
import com.zatikhoji.core.ingestion.ChangeDetector;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.DocumentProcessor;
import com.zatikhoji.core.ingestion.FileMetadata;
import com.zatikhoji.core.ingestion.FileScanner;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;
import java.util.concurrent.ArrayBlockingQueue;
import java.util.concurrent.BlockingQueue;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.concurrent.atomic.AtomicReference;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Coordinates scanning, fast-path change detection, constant-RAM streaming document parsing,
 * producer-consumer pipelining, micro-batched embedding generation, Lucene persistence,
 * and pruning of deleted files.
 */
public class IndexingService {

    private static final Logger LOGGER = LoggerFactory.getLogger(IndexingService.class);
    private static final int STREAM_TEXT_BATCH_SIZE = 8;
    private static final int PIPELINE_QUEUE_CAPACITY = 16;
    private static final long CHUNK_PROGRESS_THROTTLE_NANOS = 250_000_000L; // 250 ms
    private static final Object END_OF_STREAM = new Object();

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
     * streaming chunks in small batches and pruning any previously indexed files
     * that no longer exist on disk.
     */
    public IndexingProgress indexRoot(
            Path rootPath,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<IndexingProgress> progressCallback
    ) throws IOException {
        return indexRoot(rootPath, config, isCancelled, progressCallback, null);
    }

    /**
     * Scans and incrementally indexes all supported files under {@code rootPath},
     * emitting both folder-level progress and per-file {@link FileIndexingEvent}s.
     */
    public IndexingProgress indexRoot(
            Path rootPath,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<IndexingProgress> progressCallback,
            Consumer<FileIndexingEvent> fileEventCallback
    ) throws IOException {
        return indexRoot(rootPath, config, isCancelled, progressCallback, null, null, fileEventCallback);
    }

    /**
     * Scans and incrementally indexes all supported files under {@code rootPath},
     * emitting throttled scan progress, one batched discovery list, and per-file live events.
     */
    public IndexingProgress indexRoot(
            Path rootPath,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<IndexingProgress> progressCallback,
            Consumer<FileScanner.ScanProgress> scanProgressCallback,
            Consumer<List<FileIndexingEvent>> initialFilesCallback,
            Consumer<FileIndexingEvent> fileEventCallback
    ) throws IOException {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(config, "config must not be null");

        BooleanSupplier cancelCheck = isCancelled != null ? isCancelled : () -> false;
        Path normalizedRoot = rootPath.toAbsolutePath().normalize();

        FileScanner.ScanResult scanResult = fileScanner.scanWithDetails(
                normalizedRoot, config, cancelCheck, scanProgressCallback);
        List<FileMetadata> discoveredFiles = scanResult.files();
        List<FileScanner.SkippedOversizedFile> skippedOversized = scanResult.skippedOversized();
        int totalFiles = discoveredFiles.size();
        DocumentProcessor documentProcessor = new DocumentProcessor(config);

        if (!cancelCheck.getAsBoolean() && (initialFilesCallback != null || fileEventCallback != null)) {
            List<FileIndexingEvent> initialEvents = new ArrayList<>(discoveredFiles.size() + skippedOversized.size());
            for (FileMetadata file : discoveredFiles) {
                initialEvents.add(new FileIndexingEvent(
                        normalizedRoot, file.filePath(), FileIndexingEvent.Status.QUEUED, 0.0, "Queued"));
            }
            for (FileScanner.SkippedOversizedFile oversized : skippedOversized) {
                double sizeMb = oversized.fileSizeBytes() / (1024.0 * 1024.0);
                double limitMb = oversized.maxAllowedBytes() / (1024.0 * 1024.0);
                String detail = String.format(java.util.Locale.ROOT, "%.1f MB > %.0f MB limit", sizeMb, limitMb);
                initialEvents.add(new FileIndexingEvent(
                        normalizedRoot, oversized.filePath(),
                        FileIndexingEvent.Status.SKIPPED_OVERSIZED, 1.0, detail));
            }
            if (initialFilesCallback != null) {
                initialFilesCallback.accept(List.copyOf(initialEvents));
            } else {
                for (FileIndexingEvent ev : initialEvents) {
                    fileEventCallback.accept(ev);
                }
            }
        }

        int filesScanned = 0;
        int filesIndexed = 0;
        int filesSkipped = 0;
        Path lastFile = null;

        if (progressCallback != null && !cancelCheck.getAsBoolean()) {
            Path firstFile = totalFiles > 0 ? discoveredFiles.get(0).filePath() : null;
            progressCallback.accept(new IndexingProgress(
                    totalFiles, 0, 0, 0, firstFile, null, skippedOversized));
        }

        for (FileMetadata scannedFile : discoveredFiles) {
            if (cancelCheck.getAsBoolean()) {
                LOGGER.info("Indexing cancelled for root {} after {} files", normalizedRoot, filesScanned);
                break;
            }

            lastFile = scannedFile.filePath();
            final int scannedSoFar = filesScanned;
            final int indexedSoFar = filesIndexed;
            final int skippedSoFar = filesSkipped;

            if (progressCallback != null) {
                progressCallback.accept(new IndexingProgress(
                        totalFiles, scannedSoFar, indexedSoFar, skippedSoFar, lastFile, null, skippedOversized));
            }

            try {
                if (fileEventCallback != null) {
                    fileEventCallback.accept(new FileIndexingEvent(
                            normalizedRoot, scannedFile.filePath(),
                            FileIndexingEvent.Status.CHECKING, -1.0, "Checking changes..."));
                }
                Optional<FileMetadata> previous = indexService.getIndexedFileMetadata(scannedFile.filePath());
                ChangeDetector.Decision decision = changeDetector.evaluate(scannedFile, previous);

                if (!decision.needsIndexing()) {
                    filesSkipped++;
                    if (fileEventCallback != null) {
                        fileEventCallback.accept(new FileIndexingEvent(
                                normalizedRoot, scannedFile.filePath(),
                                FileIndexingEvent.Status.SKIPPED_UNCHANGED, 1.0, "Unchanged"));
                    }
                } else {
                    if (fileEventCallback != null) {
                        fileEventCallback.accept(new FileIndexingEvent(
                                normalizedRoot, scannedFile.filePath(),
                                FileIndexingEvent.Status.INDEXING, -1.0, "Reading file..."));
                    }
                    int indexedChunks = streamAndIndexSingleFile(
                            documentProcessor,
                            decision.metadata(),
                            cancelCheck,
                            (detail, fileProgress) -> {
                                if (progressCallback != null) {
                                    progressCallback.accept(new IndexingProgress(
                                            totalFiles, scannedSoFar, indexedSoFar, skippedSoFar,
                                            scannedFile.filePath(), detail, skippedOversized));
                                }
                                if (fileEventCallback != null) {
                                    fileEventCallback.accept(new FileIndexingEvent(
                                            normalizedRoot, scannedFile.filePath(),
                                            FileIndexingEvent.Status.INDEXING, fileProgress, detail));
                                }
                            }
                    );

                    if (cancelCheck.getAsBoolean()) {
                        // Roll back partial chunks of an interrupted file so the next run re-indexes it cleanly
                        indexService.deleteFile(scannedFile.filePath());
                        break;
                    }

                    if (indexedChunks > 0) {
                        filesIndexed++;
                        if (fileEventCallback != null) {
                            fileEventCallback.accept(new FileIndexingEvent(
                                    normalizedRoot, scannedFile.filePath(),
                                    FileIndexingEvent.Status.INDEXED, 1.0,
                                    indexedChunks == 1 ? "1 section" : indexedChunks + " sections"));
                        }
                    } else {
                        filesSkipped++;
                        if (fileEventCallback != null) {
                            fileEventCallback.accept(new FileIndexingEvent(
                                    normalizedRoot, scannedFile.filePath(),
                                    FileIndexingEvent.Status.SKIPPED_EMPTY, 1.0, "No indexable content"));
                        }
                    }
                }
            } catch (IOException | RuntimeException e) {
                LOGGER.warn("Skipping file {} due to indexing error: {}", scannedFile.filePath(), e.getMessage());
                filesSkipped++;
                if (fileEventCallback != null) {
                    fileEventCallback.accept(new FileIndexingEvent(
                            normalizedRoot, scannedFile.filePath(),
                            FileIndexingEvent.Status.FAILED, 1.0,
                            e.getMessage() != null ? e.getMessage() : e.getClass().getSimpleName()));
                }
            }

            filesScanned++;
            if (progressCallback != null) {
                progressCallback.accept(new IndexingProgress(
                        totalFiles, filesScanned, filesIndexed, filesSkipped, lastFile, null, skippedOversized));
            }
        }

        if (!cancelCheck.getAsBoolean()) {
            pruneDeletedFiles(normalizedRoot);
        }

        indexService.commit();
        return new IndexingProgress(
                totalFiles, filesScanned, filesIndexed, filesSkipped, lastFile, null, skippedOversized);
    }

    @FunctionalInterface
    private interface ChunkProgressConsumer {
        void accept(String detail, double fileProgress);
    }

    /**
     * Overlaps decoding/parsing (Producer on caller thread) with ONNX embedding + Lucene writes
     * (Consumer on a dedicated background thread) through a bounded queue for constant RAM.
     */
    private int streamAndIndexSingleFile(
            DocumentProcessor documentProcessor,
            FileMetadata metadata,
            BooleanSupplier cancelCheck,
            ChunkProgressConsumer detailCallback
    ) throws IOException {
        indexService.deleteFile(metadata.filePath());

        BlockingQueue<Object> queue = new ArrayBlockingQueue<>(PIPELINE_QUEUE_CAPACITY);
        AtomicInteger totalIndexed = new AtomicInteger(0);
        AtomicLong lastProgressNanos = new AtomicLong(0L);
        AtomicReference<Throwable> consumerError = new AtomicReference<>();
        BooleanSupplier stopCheck = () -> cancelCheck.getAsBoolean() || consumerError.get() != null;

        Thread consumerThread = new Thread(() -> {
            List<DocumentChunk> textBatch = new ArrayList<>(STREAM_TEXT_BATCH_SIZE);
            try {
                while (true) {
                    Object item = queue.poll(100, TimeUnit.MILLISECONDS);
                    if (item == null) {
                        if (cancelCheck.getAsBoolean()) {
                            break;
                        }
                        continue;
                    }
                    if (item == END_OF_STREAM) {
                        break;
                    }
                    if (cancelCheck.getAsBoolean()) {
                        break;
                    }

                    DocumentChunk chunk = (DocumentChunk) item;
                    if (chunk.modality() == ChunkModality.TEXT) {
                        textBatch.add(chunk);
                        if (textBatch.size() >= STREAM_TEXT_BATCH_SIZE) {
                            indexService.indexChunks(textBatch, embeddingService);
                            totalIndexed.addAndGet(textBatch.size());
                            textBatch.clear();
                            emitThrottledDetail(detailCallback, lastProgressNanos, chunk, totalIndexed.get());
                        }
                    } else {
                        if (!textBatch.isEmpty()) {
                            indexService.indexChunks(textBatch, embeddingService);
                            totalIndexed.addAndGet(textBatch.size());
                            textBatch.clear();
                        }
                        emitThrottledDetail(detailCallback, lastProgressNanos, chunk, totalIndexed.get() + 1);
                        indexService.indexChunks(List.of(chunk), embeddingService);
                        totalIndexed.incrementAndGet();
                    }
                }

                if (!textBatch.isEmpty() && !cancelCheck.getAsBoolean()) {
                    indexService.indexChunks(textBatch, embeddingService);
                    totalIndexed.addAndGet(textBatch.size());
                    textBatch.clear();
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
            } catch (Throwable t) {
                consumerError.compareAndSet(null, t);
            }
        }, "zati-khoji-embed-consumer");
        consumerThread.setDaemon(true);
        consumerThread.setPriority(Thread.MIN_PRIORITY);
        consumerThread.start();

        try {
            documentProcessor.processStreaming(metadata, stopCheck, chunk -> {
                while (!stopCheck.getAsBoolean()) {
                    try {
                        if (queue.offer(chunk, 100, TimeUnit.MILLISECONDS)) {
                            return;
                        }
                    } catch (InterruptedException e) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                }
            });
        } finally {
            // Signal end-of-stream so consumer drains remaining chunks and exits cleanly
            while (consumerThread.isAlive()) {
                if (cancelCheck.getAsBoolean() || consumerError.get() != null) {
                    consumerThread.interrupt();
                    break;
                }
                try {
                    if (queue.offer(END_OF_STREAM, 100, TimeUnit.MILLISECONDS)) {
                        break;
                    }
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                    consumerThread.interrupt();
                    break;
                }
            }
            try {
                while (consumerThread.isAlive()) {
                    if (cancelCheck.getAsBoolean()) {
                        consumerThread.interrupt();
                    }
                    consumerThread.join(250);
                }
            } catch (InterruptedException e) {
                Thread.currentThread().interrupt();
                consumerThread.interrupt();
            }
        }

        Throwable err = consumerError.get();
        if (err != null) {
            if (err instanceof IOException ioe) {
                throw ioe;
            }
            if (err instanceof RuntimeException re) {
                throw re;
            }
            throw new IOException("Embedding consumer failed: " + err.getMessage(), err);
        }

        return totalIndexed.get();
    }

    private static void emitThrottledDetail(
            ChunkProgressConsumer detailCallback,
            AtomicLong lastProgressNanos,
            DocumentChunk chunk,
            int chunksSoFar
    ) {
        if (detailCallback == null) {
            return;
        }
        long now = System.nanoTime();
        if (now - lastProgressNanos.get() < CHUNK_PROGRESS_THROTTLE_NANOS) {
            return;
        }
        lastProgressNanos.set(now);
        String label = chunk.locationLabel();
        String text = label != null && !label.isBlank() ? label : "section " + chunksSoFar;
        detailCallback.accept(text, chunk.progressHint());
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
