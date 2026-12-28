package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import dev.langchain4j.data.document.BlankDocumentException;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import dev.langchain4j.data.document.parser.apache.tika.ApacheTikaDocumentParser;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * General-purpose fallback chunking strategy backed by Apache Tika and recursive text splitting.
 * Handles {@code .txt}, {@code .doc}, {@code .pptx}, {@code .xlsx}, {@code .html}, {@code .rtf}, etc.
 */
public class TikaDefaultChunkingStrategy implements ChunkingStrategy {

    private static final Logger LOGGER = LoggerFactory.getLogger(TikaDefaultChunkingStrategy.class);

    private final DocumentParser documentParser;

    public TikaDefaultChunkingStrategy() {
        this(new ApacheTikaDocumentParser());
    }

    public TikaDefaultChunkingStrategy(DocumentParser documentParser) {
        this.documentParser = Objects.requireNonNull(documentParser, "documentParser must not be null");
    }

    @Override
    public boolean supports(String lowercaseExtension) {
        return true;
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        Document document;
        try (InputStream inputStream = Files.newInputStream(fileMetadata.filePath())) {
            document = documentParser.parse(inputStream);
        } catch (BlankDocumentException e) {
            LOGGER.warn("Skipping empty or blank document: {}", fileMetadata.filePath());
            return List.of();
        }

        if (document == null || document.text() == null || document.text().isBlank()) {
            return List.of();
        }

        List<DocumentChunk> chunks = new ArrayList<>();
        TextChunkingHelper.appendChunks(
                chunks,
                new AtomicInteger(0),
                fileMetadata,
                config,
                document.text(),
                null,
                null
        );
        return List.copyOf(chunks);
    }
}
