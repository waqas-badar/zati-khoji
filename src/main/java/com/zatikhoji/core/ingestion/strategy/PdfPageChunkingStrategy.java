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
import java.util.function.BooleanSupplier;
import java.util.function.Consumer;

/**
 * Page-aware streaming PDF chunking strategy powered by Apache PDFBox 3.
 * Extracts text and scanned-page renders page-by-page without holding the entire PDF's
 * chunks or images in memory, attaching {@code "Page N"} and bookmark outline headings.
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

        try (PDDocument document = Loader.loadPDF(fileMetadata.filePath().toFile())) {
            int totalPages = document.getNumberOfPages();
            if (totalPages <= 0) {
                return;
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
                if (isCancelled.getAsBoolean()) {
                    return;
                }
                stripper.setStartPage(pageNum);
                stripper.setEndPage(pageNum);

                String rawPageText = stripper.getText(document);
                String cleanedText = TextChunkingHelper.cleanExtractedPageText(rawPageText);
                String activeHeading = findActiveHeading(pageToHeading, pageNum);

                double pageProgress = (double) pageNum / totalPages;
                if (cleanedText.length() >= MIN_TEXT_CHARS_FOR_TEXT_PAGE) {
                    TextChunkingHelper.emitChunks(
                            chunk -> chunkConsumer.accept(chunk.withProgressHint(pageProgress)),
                            chunkIndexCounter,
                            fileMetadata,
                            config,
                            cleanedText,
                            "Page " + pageNum,
                            activeHeading
                    );
                } else {
                    // Image-only / scanned PDF page: render and emit immediately so image is GC'd after embedding
                    try {
                        BufferedImage renderedPage = pdfRenderer.renderImageWithDPI(
                                pageNum - 1, SCANNED_PAGE_DPI, ImageType.RGB);
                        int idx = chunkIndexCounter.getAndIncrement();
                        String description = cleanedText.isBlank()
                                ? "Scanned page " + pageNum + " of " + fileName
                                : cleanedText;
                        chunkConsumer.accept(new DocumentChunk(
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
                        ).withProgressHint(pageProgress));
                    } catch (IOException | RuntimeException e) {
                        LOGGER.warn("Could not render scanned PDF page {} of {}: {}",
                                pageNum, fileMetadata.filePath(), e.getMessage());
                    }
                }
            }
        }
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
