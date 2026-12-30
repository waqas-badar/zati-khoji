package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;

import java.io.BufferedReader;
import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Streaming heading-aware Markdown ({@code .md}) chunking strategy.
 * Reads line-by-line via {@link BufferedReader}, splits along Markdown headings
 * ({@code #}, {@code ##}, {@code ###}, etc.), and flushes oversized sections incrementally.
 */
public class MarkdownHeadingChunkingStrategy implements ChunkingStrategy {

    private static final Pattern HEADING_PATTERN = Pattern.compile("^(#{1,6})\\s+(.+?)\\s*#*$");
    private static final int MAX_SECTION_BUFFER_MULTIPLIER = 8;

    @Override
    public boolean supports(String lowercaseExtension) {
        return ".md".equals(lowercaseExtension);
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
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);
        int maxSectionBuffer = Math.max(config.chunkSize() * MAX_SECTION_BUFFER_MULTIPLIER, 8192);

        String currentHeading = null;
        StringBuilder sectionBody = new StringBuilder();
        boolean insideCodeFence = false;

        try (BufferedReader reader = Files.newBufferedReader(fileMetadata.filePath(), StandardCharsets.UTF_8)) {
            String line;
            while ((line = reader.readLine()) != null) {
                if (isCancelled.getAsBoolean()) {
                    return;
                }
                if (line.trim().startsWith("```")) {
                    insideCodeFence = !insideCodeFence;
                    sectionBody.append(line).append('\n');
                    continue;
                }

                if (!insideCodeFence) {
                    Matcher matcher = HEADING_PATTERN.matcher(line.trim());
                    if (matcher.matches()) {
                        flushSection(chunkConsumer, chunkIndexCounter, fileMetadata, config, currentHeading, sectionBody);
                        currentHeading = matcher.group(2).trim();
                        sectionBody.setLength(0);
                        continue;
                    }
                }

                sectionBody.append(line).append('\n');

                // Prevent unbounded RAM growth on giant heading-less Markdown files
                if (!insideCodeFence && sectionBody.length() >= maxSectionBuffer && line.isBlank()) {
                    flushSection(chunkConsumer, chunkIndexCounter, fileMetadata, config, currentHeading, sectionBody);
                    sectionBody.setLength(0);
                }
            }
        }

        if (!isCancelled.getAsBoolean()) {
            flushSection(chunkConsumer, chunkIndexCounter, fileMetadata, config, currentHeading, sectionBody);
        }
    }

    private static void flushSection(
            Consumer<DocumentChunk> sink,
            AtomicInteger chunkIndexCounter,
            FileMetadata fileMetadata,
            IngestionConfig config,
            String heading,
            StringBuilder body
    ) {
        String text = body.toString().trim();
        if (text.isBlank()) {
            if (heading != null && !heading.isBlank()) {
                TextChunkingHelper.emitChunks(
                        sink, chunkIndexCounter, fileMetadata, config, heading, heading, null);
            }
            return;
        }
        TextChunkingHelper.emitChunks(
                sink, chunkIndexCounter, fileMetadata, config, text, heading, heading);
    }
}
