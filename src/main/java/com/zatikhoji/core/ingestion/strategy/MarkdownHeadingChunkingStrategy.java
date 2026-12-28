package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Heading-aware Markdown ({@code .md}) chunking strategy.
 * Splits along Markdown headings ({@code #}, {@code ##}, {@code ###}, etc.) and attaches
 * the active section heading as both context and location metadata.
 */
public class MarkdownHeadingChunkingStrategy implements ChunkingStrategy {

    private static final Pattern HEADING_PATTERN = Pattern.compile("^(#{1,6})\\s+(.+?)\\s*#*$");

    @Override
    public boolean supports(String lowercaseExtension) {
        return ".md".equals(lowercaseExtension);
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        String raw = Files.readString(fileMetadata.filePath(), StandardCharsets.UTF_8);
        if (raw.isBlank()) {
            return List.of();
        }

        List<DocumentChunk> chunks = new ArrayList<>();
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);

        String currentHeading = null;
        StringBuilder sectionBody = new StringBuilder();
        boolean insideCodeFence = false;

        String[] lines = raw.replace("\r\n", "\n").replace("\r", "\n").split("\n", -1);
        for (String line : lines) {
            if (line.trim().startsWith("```")) {
                insideCodeFence = !insideCodeFence;
                sectionBody.append(line).append('\n');
                continue;
            }

            if (!insideCodeFence) {
                Matcher matcher = HEADING_PATTERN.matcher(line.trim());
                if (matcher.matches()) {
                    flushSection(chunks, chunkIndexCounter, fileMetadata, config, currentHeading, sectionBody);
                    currentHeading = matcher.group(2).trim();
                    sectionBody.setLength(0);
                    continue;
                }
            }

            sectionBody.append(line).append('\n');
        }

        flushSection(chunks, chunkIndexCounter, fileMetadata, config, currentHeading, sectionBody);
        return List.copyOf(chunks);
    }

    private static void flushSection(
            List<DocumentChunk> chunks,
            AtomicInteger chunkIndexCounter,
            FileMetadata fileMetadata,
            IngestionConfig config,
            String heading,
            StringBuilder body
    ) {
        String text = body.toString().trim();
        if (text.isBlank()) {
            if (heading != null && !heading.isBlank()) {
                TextChunkingHelper.appendChunks(
                        chunks, chunkIndexCounter, fileMetadata, config, heading, heading, null);
            }
            return;
        }
        TextChunkingHelper.appendChunks(
                chunks, chunkIndexCounter, fileMetadata, config, text, heading, heading);
    }
}
