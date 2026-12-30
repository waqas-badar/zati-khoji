package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;

import java.io.IOException;
import java.util.List;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Strategy interface for extracting and chunking a specific category of local documents.
 * Implementations are selected by file extension in {@link com.zatikhoji.core.ingestion.DocumentProcessor}.
 */
public interface ChunkingStrategy {

    /**
     * Returns {@code true} if this strategy handles files with the given lowercase extension
     * (including the leading dot, e.g. {@code ".pdf"} or {@code ".docx"}).
     */
    boolean supports(String lowercaseExtension);

    /**
     * Extracts content from the file and returns all resulting {@link DocumentChunk} instances.
     */
    List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException;

    /**
     * Streams {@link DocumentChunk} instances incrementally to {@code chunkConsumer}, checking
     * {@code isCancelled} between chunks so large files run in constant memory and cancel promptly.
     */
    default void extractAndStream(
            FileMetadata fileMetadata,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<DocumentChunk> chunkConsumer
    ) throws IOException {
        if (isCancelled.getAsBoolean()) {
            return;
        }
        for (DocumentChunk chunk : extractAndChunk(fileMetadata, config)) {
            if (isCancelled.getAsBoolean()) {
                return;
            }
            chunkConsumer.accept(chunk);
        }
    }
}
