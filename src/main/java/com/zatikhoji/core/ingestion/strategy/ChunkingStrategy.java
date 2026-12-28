package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;

import java.io.IOException;
import java.util.List;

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
     * Extracts text from the file and splits it into {@link DocumentChunk} instances.
     */
    List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException;
}
