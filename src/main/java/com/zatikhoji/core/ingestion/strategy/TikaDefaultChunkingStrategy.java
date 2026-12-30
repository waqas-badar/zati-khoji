package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import dev.langchain4j.data.document.BlankDocumentException;
import dev.langchain4j.data.document.Document;
import dev.langchain4j.data.document.DocumentParser;
import org.apache.tika.exception.TikaException;
import org.apache.tika.metadata.Metadata;
import org.apache.tika.metadata.TikaCoreProperties;
import org.apache.tika.parser.AutoDetectParser;
import org.apache.tika.parser.ParseContext;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.xml.sax.SAXException;
import org.xml.sax.helpers.DefaultHandler;

import java.io.BufferedInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Streaming general-purpose chunking strategy backed by Apache Tika's SAX {@link AutoDetectParser}.
 * Emits overlapping {@link DocumentChunk}s as SAX character events arrive, keeping RAM constant
 * even for very large {@code .txt}, {@code .log}, {@code .html}, {@code .xml}, and {@code .epub} files.
 */
public class TikaDefaultChunkingStrategy implements ChunkingStrategy {

    private static final Logger LOGGER = LoggerFactory.getLogger(TikaDefaultChunkingStrategy.class);

    private final DocumentParser customDocumentParser;
    private final AutoDetectParser streamingParser = new AutoDetectParser();

    public TikaDefaultChunkingStrategy() {
        this.customDocumentParser = null;
    }

    public TikaDefaultChunkingStrategy(DocumentParser documentParser) {
        this.customDocumentParser = Objects.requireNonNull(documentParser, "documentParser must not be null");
    }

    @Override
    public boolean supports(String lowercaseExtension) {
        return true;
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        List<DocumentChunk> chunks = new ArrayList<>();
        extractAndStream(fileMetadata, config, () -> false, chunks::add);
        return List.copyOf(chunks);
    }

    @Override
    public void extractAndStream(
            FileMetadata fileMetadata,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<DocumentChunk> chunkConsumer
    ) throws IOException {
        if (customDocumentParser != null) {
            Document document;
            try (InputStream inputStream = Files.newInputStream(fileMetadata.filePath())) {
                document = customDocumentParser.parse(inputStream);
            } catch (BlankDocumentException e) {
                LOGGER.warn("Skipping empty or blank document: {}", fileMetadata.filePath());
                return;
            }
            if (document != null && document.text() != null && !document.text().isBlank()) {
                TextChunkingHelper.emitChunks(
                        chunkConsumer, new AtomicInteger(0), fileMetadata, config, document.text(), null, null);
            }
            return;
        }

        Metadata metadata = new Metadata();
        if (fileMetadata.filePath().getFileName() != null) {
            metadata.set(TikaCoreProperties.RESOURCE_NAME_KEY, fileMetadata.filePath().getFileName().toString());
        }

        StreamingChunkContentHandler handler = new StreamingChunkContentHandler(
                fileMetadata, config, isCancelled, chunkConsumer);

        try (InputStream in = new BufferedInputStream(Files.newInputStream(fileMetadata.filePath()), 64 * 1024)) {
            streamingParser.parse(in, handler, metadata, new ParseContext());
        } catch (CancelledSaxException ignored) {
            // Cancelled cleanly mid-stream
        } catch (SAXException | TikaException e) {
            if (isCancelled.getAsBoolean()) {
                return;
            }
            throw new IOException("Tika failed to parse " + fileMetadata.filePath() + ": " + e.getMessage(), e);
        }

        if (handler.emittedCount() == 0 && !isCancelled.getAsBoolean()) {
            LOGGER.warn("Skipping empty or blank document: {}", fileMetadata.filePath());
        }
    }

    private static final class CancelledSaxException extends SAXException {
        CancelledSaxException() {
            super("Streaming parse cancelled");
        }
    }

    /**
     * SAX {@link DefaultHandler} that flushes overlapping chunks on the fly so Tika never buffers
     * the entire document text in heap.
     */
    private static final class StreamingChunkContentHandler extends DefaultHandler {

        private final FileMetadata fileMetadata;
        private final String normalizedPathKey;
        private final int chunkSize;
        private final int chunkOverlap;
        private final int flushThreshold;
        private final BooleanSupplier isCancelled;
        private final Consumer<DocumentChunk> sink;
        private final StringBuilder buffer = new StringBuilder();
        private final AtomicInteger chunkIndex = new AtomicInteger(0);

        StreamingChunkContentHandler(
                FileMetadata fileMetadata,
                IngestionConfig config,
                BooleanSupplier isCancelled,
                Consumer<DocumentChunk> sink
        ) {
            this.fileMetadata = fileMetadata;
            this.normalizedPathKey = fileMetadata.filePath().toAbsolutePath().normalize().toString();
            this.chunkSize = config.chunkSize();
            this.chunkOverlap = Math.min(config.chunkOverlap(), Math.max(0, config.chunkSize() - 1));
            this.flushThreshold = chunkSize + Math.max(200, chunkOverlap);
            this.isCancelled = isCancelled;
            this.sink = sink;
        }

        int emittedCount() {
            return chunkIndex.get();
        }

        @Override
        public void characters(char[] ch, int start, int length) throws SAXException {
            if (isCancelled.getAsBoolean()) {
                throw new CancelledSaxException();
            }
            if (length <= 0) {
                return;
            }
            buffer.append(ch, start, length);
            while (buffer.length() >= flushThreshold) {
                if (isCancelled.getAsBoolean()) {
                    throw new CancelledSaxException();
                }
                emitOneChunk();
            }
        }

        @Override
        public void endDocument() throws SAXException {
            if (isCancelled.getAsBoolean()) {
                return;
            }
            while (buffer.length() > chunkSize) {
                if (isCancelled.getAsBoolean()) {
                    return;
                }
                emitOneChunk();
            }
            String tail = buffer.toString().trim();
            if (!tail.isEmpty()) {
                int idx = chunkIndex.getAndIncrement();
                sink.accept(new DocumentChunk(
                        normalizedPathKey + "#" + idx,
                        fileMetadata.filePath(),
                        fileMetadata.rootPath(),
                        tail,
                        idx,
                        fileMetadata.fileSize(),
                        fileMetadata.lastModifiedMillis(),
                        fileMetadata.sha256Hash(),
                        null
                ));
            }
            buffer.setLength(0);
        }

        private void emitOneChunk() {
            int splitPos = findSplitBoundary(buffer, chunkSize);
            String chunkText = buffer.substring(0, splitPos).trim();
            if (!chunkText.isEmpty()) {
                int idx = chunkIndex.getAndIncrement();
                sink.accept(new DocumentChunk(
                        normalizedPathKey + "#" + idx,
                        fileMetadata.filePath(),
                        fileMetadata.rootPath(),
                        chunkText,
                        idx,
                        fileMetadata.fileSize(),
                        fileMetadata.lastModifiedMillis(),
                        fileMetadata.sha256Hash(),
                        null
                ));
            }
            int keepFrom = Math.max(0, splitPos - chunkOverlap);
            if (keepFrom == 0) {
                keepFrom = splitPos;
            }
            buffer.delete(0, keepFrom);
        }

        private static int findSplitBoundary(StringBuilder sb, int targetLen) {
            int limit = Math.min(sb.length(), targetLen);
            int minAcceptable = Math.max(1, targetLen / 2);
            // Prefer paragraph break, then newline, then whitespace
            for (int i = limit; i >= minAcceptable; i--) {
                if (i < sb.length() && sb.charAt(i - 1) == '\n' && sb.charAt(i) == '\n') {
                    return i;
                }
            }
            for (int i = limit; i >= minAcceptable; i--) {
                if (sb.charAt(i - 1) == '\n') {
                    return i;
                }
            }
            for (int i = limit; i >= minAcceptable; i--) {
                if (Character.isWhitespace(sb.charAt(i - 1))) {
                    return i;
                }
            }
            return limit;
        }
    }
}
