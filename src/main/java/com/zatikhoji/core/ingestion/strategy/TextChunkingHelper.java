package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentSplitter;
import dev.langchain4j.data.document.splitter.DocumentSplitters;
import dev.langchain4j.data.segment.TextSegment;

import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Shared text normalization and chunk-building utilities for {@link ChunkingStrategy} implementations.
 */
final class TextChunkingHelper {

    private TextChunkingHelper() {
    }

    /**
     * Normalizes common PDF text-extraction artifacts:
     * joins hyphenated line breaks and collapses stray mid-sentence newlines while keeping paragraph breaks.
     */
    static String cleanExtractedPageText(String rawText) {
        if (rawText == null || rawText.isBlank()) {
            return "";
        }
        String normalized = rawText.replace("\r\n", "\n").replace("\r", "\n");
        // Join words split by hyphen at end of line: "notifica-\ntion" -> "notification"
        normalized = normalized.replaceAll("([\\p{L}])-[ \t]*\\n[ \t]*([\\p{L}])", "$1$2");
        // Preserve blank-line paragraph breaks, collapse excessive blank lines
        normalized = normalized.replaceAll("\\n[ \t]*\\n+", "\n\n");
        // Collapse single visual line breaks inside a paragraph into spaces
        normalized = normalized.replaceAll("(?<!\\n)\\n(?!\\n)", " ");
        // Collapse repeated horizontal spaces
        normalized = normalized.replaceAll("[ \\t]{2,}", " ");
        return normalized.trim();
    }

    /**
     * Splits {@code text} using the configured recursive splitter and appends resulting
     * {@link DocumentChunk} items to {@code target}, preserving sequential chunk indices.
     */
    static void appendChunks(
            List<DocumentChunk> target,
            AtomicInteger chunkIndexCounter,
            FileMetadata fileMetadata,
            IngestionConfig config,
            String text,
            String locationLabel,
            String optionalContextPrefix
    ) {
        if (text == null || text.isBlank()) {
            return;
        }

        String prefix = (optionalContextPrefix != null && !optionalContextPrefix.isBlank())
                ? optionalContextPrefix.trim() + "\n"
                : "";

        int effectiveChunkSize = Math.max(100, config.chunkSize() - prefix.length());
        int effectiveOverlap = Math.min(config.chunkOverlap(), effectiveChunkSize - 1);
        DocumentSplitter splitter = DocumentSplitters.recursive(effectiveChunkSize, Math.max(0, effectiveOverlap));

        List<TextSegment> segments = splitter.split(Document.from(text));
        if (segments == null || segments.isEmpty()) {
            return;
        }

        String normalizedPathKey = fileMetadata.filePath().toAbsolutePath().normalize().toString();
        for (TextSegment segment : segments) {
            if (segment == null || segment.text() == null || segment.text().isBlank()) {
                continue;
            }
            int idx = chunkIndexCounter.getAndIncrement();
            String content = prefix.isEmpty() ? segment.text().trim() : prefix + segment.text().trim();
            target.add(new DocumentChunk(
                    normalizedPathKey + "#" + idx,
                    fileMetadata.filePath(),
                    fileMetadata.rootPath(),
                    content,
                    idx,
                    fileMetadata.fileSize(),
                    fileMetadata.lastModifiedMillis(),
                    fileMetadata.sha256Hash(),
                    locationLabel
            ));
        }
    }
}
