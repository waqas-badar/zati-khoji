package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;

import java.nio.file.Path;
import java.util.List;
import java.util.Set;

/**
 * Vision chunking strategy for standalone image files ({@code .jpg}, {@code .jpeg},
 * {@code .png}, {@code .webp}, {@code .bmp}).
 * Produces a single {@link ChunkModality#IMAGE} chunk; image pixels are loaded on demand
 * during embedding to keep memory usage low.
 */
public class ImageChunkingStrategy implements ChunkingStrategy {

    private static final Set<String> SUPPORTED = Set.of(
            ".jpg", ".jpeg", ".png", ".gif", ".tif", ".tiff", ".webp", ".bmp"
    );

    @Override
    public boolean supports(String lowercaseExtension) {
        return SUPPORTED.contains(lowercaseExtension);
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) {
        Path filePath = fileMetadata.filePath().toAbsolutePath().normalize();
        String fileName = filePath.getFileName() != null ? filePath.getFileName().toString() : filePath.toString();
        String readableName = fileName.replace('_', ' ').replace('-', ' ');

        DocumentChunk chunk = new DocumentChunk(
                filePath + "#0",
                fileMetadata.filePath(),
                fileMetadata.rootPath(),
                "Image: " + readableName,
                0,
                fileMetadata.fileSize(),
                fileMetadata.lastModifiedMillis(),
                fileMetadata.sha256Hash(),
                "Image",
                ChunkModality.IMAGE,
                null
        );
        return List.of(chunk);
    }
}
