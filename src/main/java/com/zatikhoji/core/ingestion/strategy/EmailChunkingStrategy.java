package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import org.apache.tika.exception.TikaException;
import org.apache.tika.metadata.Metadata;
import org.apache.tika.metadata.TikaCoreProperties;
import org.apache.tika.parser.AutoDetectParser;
import org.apache.tika.parser.ParseContext;
import org.apache.tika.sax.BodyContentHandler;
import org.xml.sax.SAXException;

import java.io.BufferedReader;
import java.io.ByteArrayInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Header-aware email chunking strategy for {@code .eml}, {@code .msg} (Outlook), and {@code .mbox}.
 * Extracts structured email metadata ({@code From}, {@code To}, {@code Date}, {@code Subject})
 * and prepends it to every chunk so hybrid search accurately matches queries like
 * "email from xyz@abc.com about quote".
 */
public class EmailChunkingStrategy implements ChunkingStrategy {

    private static final Set<String> SUPPORTED = Set.of(".eml", ".msg", ".mbox");

    private final AutoDetectParser parser = new AutoDetectParser();

    @Override
    public boolean supports(String lowercaseExtension) {
        return SUPPORTED.contains(lowercaseExtension);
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
        String name = fileMetadata.filePath().getFileName() != null
                ? fileMetadata.filePath().getFileName().toString().toLowerCase(Locale.ROOT)
                : "";

        if (name.endsWith(".mbox")) {
            streamMbox(fileMetadata, config, isCancelled, chunkConsumer);
            return;
        }

        if (isCancelled.getAsBoolean()) {
            return;
        }
        List<DocumentChunk> chunks = new ArrayList<>();
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);
        try (InputStream in = Files.newInputStream(fileMetadata.filePath())) {
            parseSingleEmail(in, fileMetadata.filePath().getFileName().toString(),
                    fileMetadata, config, chunks, chunkIndexCounter);
        }
        for (DocumentChunk c : chunks) {
            if (isCancelled.getAsBoolean()) {
                return;
            }
            chunkConsumer.accept(c);
        }
    }

    private void streamMbox(
            FileMetadata fileMetadata,
            IngestionConfig config,
            BooleanSupplier isCancelled,
            Consumer<DocumentChunk> chunkConsumer
    ) throws IOException {
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);
        StringBuilder currentMessage = new StringBuilder();
        int messageNumber = 0;

        try (BufferedReader reader = Files.newBufferedReader(fileMetadata.filePath(), StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (isCancelled.getAsBoolean()) {
                    return;
                }
                if (line.startsWith("From ") && !currentMessage.isEmpty()) {
                    messageNumber++;
                    List<DocumentChunk> msgChunks = new ArrayList<>();
                    parseMboxMessage(currentMessage.toString(), messageNumber,
                            fileMetadata, config, msgChunks, chunkIndexCounter);
                    for (DocumentChunk c : msgChunks) {
                        if (isCancelled.getAsBoolean()) {
                            return;
                        }
                        chunkConsumer.accept(c);
                    }
                    currentMessage.setLength(0);
                    continue;
                }
                if (line.startsWith("From ") && currentMessage.isEmpty()) {
                    continue;
                }
                currentMessage.append(line).append("\r\n");
            }
        }

        if (!currentMessage.isEmpty() && !isCancelled.getAsBoolean()) {
            messageNumber++;
            List<DocumentChunk> msgChunks = new ArrayList<>();
            parseMboxMessage(currentMessage.toString(), messageNumber,
                    fileMetadata, config, msgChunks, chunkIndexCounter);
            for (DocumentChunk c : msgChunks) {
                if (isCancelled.getAsBoolean()) {
                    return;
                }
                chunkConsumer.accept(c);
            }
        }
    }

    private void parseMboxMessage(
            String rawRfc822,
            int messageNumber,
            FileMetadata fileMetadata,
            IngestionConfig config,
            List<DocumentChunk> target,
            AtomicInteger chunkIndexCounter
    ) throws IOException {
        if (rawRfc822.isBlank()) {
            return;
        }
        try (InputStream in = new ByteArrayInputStream(rawRfc822.getBytes(StandardCharsets.UTF_8))) {
            parseSingleEmail(in, "message-" + messageNumber + ".eml",
                    fileMetadata, config, target, chunkIndexCounter);
        }
    }

    private void parseSingleEmail(
            InputStream inputStream,
            String resourceName,
            FileMetadata fileMetadata,
            IngestionConfig config,
            List<DocumentChunk> target,
            AtomicInteger chunkIndexCounter
    ) throws IOException {
        Metadata metadata = new Metadata();
        metadata.set(TikaCoreProperties.RESOURCE_NAME_KEY, resourceName);
        BodyContentHandler handler = new BodyContentHandler(-1);

        try {
            parser.parse(inputStream, handler, metadata, new ParseContext());
        } catch (SAXException | TikaException e) {
            throw new IOException("Failed to parse email " + resourceName + ": " + e.getMessage(), e);
        }

        String from = firstNonBlank(metadata.get("Message:From"), metadata.get("Message-From"),
                metadata.get(TikaCoreProperties.CREATOR));
        String to = firstNonBlank(metadata.get("Message:To"), metadata.get("Message-To"));
        String subject = firstNonBlank(metadata.get(TikaCoreProperties.TITLE), metadata.get("subject"));
        String date = firstNonBlank(metadata.get(TikaCoreProperties.CREATED), metadata.get("Creation-Date"));

        StringBuilder headerBlock = new StringBuilder();
        if (from != null) {
            headerBlock.append("From: ").append(from).append('\n');
        }
        if (to != null) {
            headerBlock.append("To: ").append(to).append('\n');
        }
        if (date != null) {
            headerBlock.append("Date: ").append(date).append('\n');
        }
        if (subject != null) {
            headerBlock.append("Subject: ").append(subject).append('\n');
        }

        String headerContext = headerBlock.toString().trim();
        String body = handler.toString().trim();
        String locationLabel = subject != null
                ? "Subject: " + subject
                : (from != null ? "From: " + from : null);

        if (body.isBlank() && !headerContext.isBlank()) {
            TextChunkingHelper.appendChunks(
                    target, chunkIndexCounter, fileMetadata, config, headerContext, locationLabel, null);
        } else {
            TextChunkingHelper.appendChunks(
                    target, chunkIndexCounter, fileMetadata, config, body, locationLabel, headerContext);
        }
    }

    private static String firstNonBlank(String... candidates) {
        for (String c : candidates) {
            if (c != null && !c.isBlank()) {
                return c.trim();
            }
        }
        return null;
    }
}

