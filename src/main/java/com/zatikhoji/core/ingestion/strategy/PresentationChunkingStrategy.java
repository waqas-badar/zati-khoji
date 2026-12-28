package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import org.apache.poi.xslf.usermodel.XMLSlideShow;
import org.apache.poi.xslf.usermodel.XSLFNotes;
import org.apache.poi.xslf.usermodel.XSLFShape;
import org.apache.poi.xslf.usermodel.XSLFSlide;
import org.apache.poi.xslf.usermodel.XSLFTable;
import org.apache.poi.xslf.usermodel.XSLFTableCell;
import org.apache.poi.xslf.usermodel.XSLFTableRow;
import org.apache.poi.xslf.usermodel.XSLFTextShape;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Slide-aware PowerPoint ({@code .pptx}) chunking strategy powered by Apache POI.
 * Extracts text shapes, tables, and speaker notes per slide and tags each chunk with {@code "Slide N"}.
 */
public class PresentationChunkingStrategy implements ChunkingStrategy {

    @Override
    public boolean supports(String lowercaseExtension) {
        return ".pptx".equals(lowercaseExtension);
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        List<DocumentChunk> chunks = new ArrayList<>();
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);

        try (InputStream in = Files.newInputStream(fileMetadata.filePath());
             XMLSlideShow slideShow = new XMLSlideShow(in)) {

            int slideNumber = 0;
            for (XSLFSlide slide : slideShow.getSlides()) {
                slideNumber++;
                StringBuilder slideText = new StringBuilder();
                extractShapes(slide.getShapes(), slideText);

                XSLFNotes notes = slide.getNotes();
                if (notes != null) {
                    StringBuilder notesText = new StringBuilder();
                    extractShapes(notes.getShapes(), notesText);
                    String cleanedNotes = notesText.toString().trim();
                    if (!cleanedNotes.isBlank()) {
                        slideText.append("\nNotes: ").append(cleanedNotes);
                    }
                }

                String combined = slideText.toString().trim();
                if (!combined.isBlank()) {
                    TextChunkingHelper.appendChunks(
                            chunks,
                            chunkIndexCounter,
                            fileMetadata,
                            config,
                            combined,
                            "Slide " + slideNumber,
                            null
                    );
                }
            }
        }

        return List.copyOf(chunks);
    }

    private static void extractShapes(List<XSLFShape> shapes, StringBuilder target) {
        if (shapes == null) {
            return;
        }
        for (XSLFShape shape : shapes) {
            if (shape instanceof XSLFTextShape textShape) {
                String text = textShape.getText();
                if (text != null && !text.isBlank()) {
                    target.append(text.trim()).append("\n\n");
                }
            } else if (shape instanceof XSLFTable table) {
                for (XSLFTableRow row : table.getRows()) {
                    List<String> cells = new ArrayList<>();
                    for (XSLFTableCell cell : row.getCells()) {
                        String text = cell.getText();
                        if (text != null && !text.isBlank()) {
                            cells.add(text.trim());
                        }
                    }
                    if (!cells.isEmpty()) {
                        target.append(String.join(" | ", cells)).append('\n');
                    }
                }
                target.append('\n');
            }
        }
    }
}

