package com.zatikhoji.core.ingestion;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.strategy.AudioChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.ChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.EmailChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.ImageChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.MarkdownHeadingChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.PdfPageChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.PresentationChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.TikaDefaultChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.VideoChunkingStrategy;
import com.zatikhoji.core.ingestion.strategy.WordPageChunkingStrategy;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Path;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Routes local files to the appropriate file-type-specific {@link ChunkingStrategy}
 * (e.g., page-aware PDF, page-aware Word, heading-aware Markdown, or Tika fallback).
 */
public class DocumentProcessor {

    private static final Logger LOGGER = LoggerFactory.getLogger(DocumentProcessor.class);

    private final IngestionConfig config;
    private final List<ChunkingStrategy> strategies;
    private final ChunkingStrategy fallbackStrategy;

    public DocumentProcessor(IngestionConfig config) {
        this(
                config,
                List.of(
                        new PdfPageChunkingStrategy(),
                        new WordPageChunkingStrategy(),
                        new PresentationChunkingStrategy(),
                        new EmailChunkingStrategy(),
                        new ImageChunkingStrategy(),
                        new AudioChunkingStrategy(),
                        new VideoChunkingStrategy(),
                        new MarkdownHeadingChunkingStrategy()
                ),
                new TikaDefaultChunkingStrategy()
        );
    }

    public DocumentProcessor(
            IngestionConfig config,
            List<ChunkingStrategy> strategies,
            ChunkingStrategy fallbackStrategy
    ) {
        this.config = Objects.requireNonNull(config, "config must not be null");
        this.strategies = List.copyOf(Objects.requireNonNull(strategies, "strategies must not be null"));
        this.fallbackStrategy = Objects.requireNonNull(fallbackStrategy, "fallbackStrategy must not be null");
    }

    /**
     * Extracts text and splits {@code fileMetadata} into {@link DocumentChunk}s using
     * the first matching {@link ChunkingStrategy}.
     * Empty, corrupt, or unreadable files are logged and yield an empty list.
     */
    public List<DocumentChunk> process(FileMetadata fileMetadata) {
        Objects.requireNonNull(fileMetadata, "fileMetadata must not be null");

        Path filePath = fileMetadata.filePath();
        String extension = extractLowercaseExtension(filePath);
        ChunkingStrategy strategy = selectStrategy(extension);

        try {
            return strategy.extractAndChunk(fileMetadata, config);
        } catch (IOException | RuntimeException e) {
            LOGGER.warn("Failed to parse document {} with {}: {}",
                    filePath, strategy.getClass().getSimpleName(), e.getMessage());
            return List.of();
        }
    }

    /**
     * Streams extracted {@link DocumentChunk}s incrementally to {@code chunkConsumer} without
     * holding the entire file's chunks in memory.
     *
     * @return number of chunks emitted before completion or cancellation
     */
    public int processStreaming(
            FileMetadata fileMetadata,
            BooleanSupplier isCancelled,
            Consumer<DocumentChunk> chunkConsumer
    ) {
        Objects.requireNonNull(fileMetadata, "fileMetadata must not be null");
        Objects.requireNonNull(chunkConsumer, "chunkConsumer must not be null");
        BooleanSupplier cancelCheck = isCancelled != null ? isCancelled : () -> false;

        Path filePath = fileMetadata.filePath();
        String extension = extractLowercaseExtension(filePath);
        ChunkingStrategy strategy = selectStrategy(extension);
        AtomicInteger emitted = new AtomicInteger(0);

        try {
            strategy.extractAndStream(fileMetadata, config, cancelCheck, chunk -> {
                emitted.incrementAndGet();
                chunkConsumer.accept(chunk);
            });
        } catch (IOException | RuntimeException e) {
            LOGGER.warn("Failed to stream document {} with {}: {}",
                    filePath, strategy.getClass().getSimpleName(), e.getMessage());
        }
        return emitted.get();
    }

    ChunkingStrategy selectStrategy(String lowercaseExtension) {
        for (ChunkingStrategy strategy : strategies) {
            if (strategy.supports(lowercaseExtension)) {
                return strategy;
            }
        }
        return fallbackStrategy;
    }

    private static String extractLowercaseExtension(Path filePath) {
        Path fileName = filePath.getFileName();
        if (fileName == null) {
            return "";
        }
        String name = fileName.toString();
        int lastDot = name.lastIndexOf('.');
        if (lastDot < 0 || lastDot == name.length() - 1) {
            return "";
        }
        return name.substring(lastDot).toLowerCase(Locale.ROOT);
    }
}
