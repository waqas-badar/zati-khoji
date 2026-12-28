package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import org.apache.pdfbox.Loader;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.interactive.documentnavigation.outline.PDDocumentOutline;
import org.apache.pdfbox.pdmodel.interactive.documentnavigation.outline.PDOutlineItem;
import org.apache.pdfbox.rendering.ImageType;
import org.apache.pdfbox.rendering.PDFRenderer;
import org.apache.pdfbox.text.PDFTextStripper;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.TreeMap;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Page-aware PDF chunking strategy powered by Apache PDFBox.
 * Extracts text page-by-page, cleans broken PDF line wraps, attaches {@code "Page N"}
 * location metadata, and injects PDF outline/bookmark section headings when available.
 */
public class PdfPageChunkingStrategy implements ChunkingStrategy {

    private static final Logger LOGGER = LoggerFactory.getLogger(PdfPageChunkingStrategy.class);
    private static final int MIN_TEXT_CHARS_FOR_TEXT_PAGE = 20;
    private static final float SCANNED_PAGE_DPI = 150.0f;

    @Override
    public boolean supports(String lowercaseExtension) {
        return ".pdf".equals(lowercaseExtension);
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        List<DocumentChunk> chunks = new ArrayList<>();
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);

        try (PDDocument document = Loader.loadPDF(fileMetadata.filePath().toFile())) {
            int totalPages = document.getNumberOfPages();
            if (totalPages <= 0) {
                return List.of();
            }

            TreeMap<Integer, String> pageToHeading = extractOutlineHeadings(document);
            PDFTextStripper stripper = new PDFTextStripper();
            stripper.setSortByPosition(true);
            PDFRenderer pdfRenderer = new PDFRenderer(document);
            String normalizedPathKey = fileMetadata.filePath().toAbsolutePath().normalize().toString();
            String fileName = fileMetadata.filePath().getFileName() != null
                    ? fileMetadata.filePath().getFileName().toString()
                    : normalizedPathKey;

            for (int pageNum = 1; pageNum <= totalPages; pageNum++) {
                stripper.setStartPage(pageNum);
                stripper.setEndPage(pageNum);

                String rawPageText = stripper.getText(document);
                String cleanedText = TextChunkingHelper.cleanExtractedPageText(rawPageText);
                String activeHeading = findActiveHeading(pageToHeading, pageNum);

                if (cleanedText.length() >= MIN_TEXT_CHARS_FOR_TEXT_PAGE) {
                    TextChunkingHelper.appendChunks(
                            chunks,
                            chunkIndexCounter,
                            fileMetadata,
                            config,
                            cleanedText,
                            "Page " + pageNum,
                            activeHeading
                    );
                } else {
                    // Image-only / scanned PDF page: render to image for Vision embedding
                    try {
                        BufferedImage renderedPage = pdfRenderer.renderImageWithDPI(
                                pageNum - 1, SCANNED_PAGE_DPI, ImageType.RGB);
                        int idx = chunkIndexCounter.getAndIncrement();
                        String description = cleanedText.isBlank()
                                ? "Scanned page " + pageNum + " of " + fileName
                                : cleanedText;
                        chunks.add(new DocumentChunk(
                                normalizedPathKey + "#" + idx,
                                fileMetadata.filePath(),
                                fileMetadata.rootPath(),
                                description,
                                idx,
                                fileMetadata.fileSize(),
                                fileMetadata.lastModifiedMillis(),
                                fileMetadata.sha256Hash(),
                                "Page " + pageNum + " (Scanned)",
                                ChunkModality.IMAGE,
                                renderedPage
                        ));
                    } catch (IOException | RuntimeException e) {
                        LOGGER.warn("Could not render scanned PDF page {} of {}: {}",
                                pageNum, fileMetadata.filePath(), e.getMessage());
                    }
                }
            }
        }

        return List.copyOf(chunks);
    }

    private static TreeMap<Integer, String> extractOutlineHeadings(PDDocument document) {
        TreeMap<Integer, String> headings = new TreeMap<>();
        try {
            PDDocumentOutline outline = document.getDocumentCatalog().getDocumentOutline();
            if (outline != null) {
                collectOutlineItems(document, outline.getFirstChild(), headings);
            }
        } catch (IOException | RuntimeException e) {
            LOGGER.debug("Could not read PDF outline bookmarks: {}", e.getMessage());
        }
        return headings;
    }

    private static void collectOutlineItems(
            PDDocument document,
            PDOutlineItem item,
            TreeMap<Integer, String> headings
    ) throws IOException {
        PDOutlineItem current = item;
        while (current != null) {
            String title = current.getTitle();
            if (title != null && !title.isBlank()) {
                PDPage destPage = current.findDestinationPage(document);
                if (destPage != null) {
                    int pageIndex = document.getPages().indexOf(destPage);
                    if (pageIndex >= 0) {
                        headings.putIfAbsent(pageIndex + 1, title.trim());
                    }
                }
            }
            if (current.getFirstChild() != null) {
                collectOutlineItems(document, current.getFirstChild(), headings);
            }
            current = current.getNextSibling();
        }
    }

    private static String findActiveHeading(TreeMap<Integer, String> pageToHeading, int pageNum) {
        if (pageToHeading.isEmpty()) {
            return null;
        }
        Map.Entry<Integer, String> entry = pageToHeading.floorEntry(pageNum);
        return entry != null ? entry.getValue() : null;
    }
}
