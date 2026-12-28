package com.zatikhoji.core.ingestion.strategy;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import org.apache.poi.xwpf.usermodel.IBodyElement;
import org.apache.poi.xwpf.usermodel.XWPFDocument;
import org.apache.poi.xwpf.usermodel.XWPFParagraph;
import org.apache.poi.xwpf.usermodel.XWPFRun;
import org.apache.poi.xwpf.usermodel.XWPFTable;
import org.apache.poi.xwpf.usermodel.XWPFTableCell;
import org.apache.poi.xwpf.usermodel.XWPFTableRow;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.CTBr;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.CTR;
import org.openxmlformats.schemas.wordprocessingml.x2006.main.STBrType;

import java.io.IOException;
import java.io.InputStream;
import java.nio.file.Files;
import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Page-aware Word ({@code .docx}) chunking strategy powered by Apache POI.
 * Detects explicit page breaks ({@code pageBreakBefore} and {@code <w:br w:type="page"/>})
 * as well as Word's rendered page break markers ({@code <w:lastRenderedPageBreak/>})
 * so chunks carry {@code "Page N"} location metadata.
 */
public class WordPageChunkingStrategy implements ChunkingStrategy {

    @Override
    public boolean supports(String lowercaseExtension) {
        return ".docx".equals(lowercaseExtension);
    }

    @Override
    public List<DocumentChunk> extractAndChunk(FileMetadata fileMetadata, IngestionConfig config) throws IOException {
        Map<Integer, StringBuilder> pageBuffers = new LinkedHashMap<>();
        int currentPage = 1;

        try (InputStream in = Files.newInputStream(fileMetadata.filePath());
             XWPFDocument document = new XWPFDocument(in)) {

            for (IBodyElement element : document.getBodyElements()) {
                if (element instanceof XWPFParagraph paragraph) {
                    if (paragraph.isPageBreak() && hasContent(pageBuffers.get(currentPage))) {
                        currentPage++;
                    }
                    currentPage = extractParagraph(paragraph, pageBuffers, currentPage);
                } else if (element instanceof XWPFTable table) {
                    appendTable(table, pageBuffers.computeIfAbsent(currentPage, k -> new StringBuilder()));
                }
            }
        }

        List<DocumentChunk> chunks = new ArrayList<>();
        AtomicInteger chunkIndexCounter = new AtomicInteger(0);

        for (Map.Entry<Integer, StringBuilder> entry : pageBuffers.entrySet()) {
            String pageText = entry.getValue().toString().trim();
            if (pageText.isBlank()) {
                continue;
            }
            TextChunkingHelper.appendChunks(
                    chunks,
                    chunkIndexCounter,
                    fileMetadata,
                    config,
                    pageText,
                    "Page " + entry.getKey(),
                    null
            );
        }

        return List.copyOf(chunks);
    }

    private static int extractParagraph(
            XWPFParagraph paragraph,
            Map<Integer, StringBuilder> pageBuffers,
            int currentPage
    ) {
        List<XWPFRun> runs = paragraph.getRuns();
        if (runs == null || runs.isEmpty()) {
            String text = paragraph.getText();
            if (text != null && !text.isBlank()) {
                StringBuilder buf = pageBuffers.computeIfAbsent(currentPage, k -> new StringBuilder());
                buf.append(text.trim()).append("\n\n");
            }
            return currentPage;
        }

        int page = currentPage;
        StringBuilder currentParagraphText = new StringBuilder();

        for (XWPFRun run : runs) {
            CTR ctr = run.getCTR();
            boolean hasRenderedPageBreak = ctr != null && !ctr.getLastRenderedPageBreakList().isEmpty();
            if (hasRenderedPageBreak) {
                flushParagraphText(pageBuffers, page, currentParagraphText);
                if (hasContent(pageBuffers.get(page))) {
                    page++;
                }
            }

            String runText = run.text();
            if (runText != null && !runText.isEmpty()) {
                currentParagraphText.append(runText);
            }

            if (ctr != null && hasExplicitPageBreak(ctr)) {
                flushParagraphText(pageBuffers, page, currentParagraphText);
                page++;
            }
        }

        flushParagraphText(pageBuffers, page, currentParagraphText);
        return page;
    }

    private static boolean hasExplicitPageBreak(CTR ctr) {
        for (CTBr br : ctr.getBrList()) {
            if (br.getType() == STBrType.PAGE) {
                return true;
            }
        }
        return false;
    }

    private static void flushParagraphText(
            Map<Integer, StringBuilder> pageBuffers,
            int page,
            StringBuilder paragraphText
    ) {
        String trimmed = paragraphText.toString().trim();
        if (!trimmed.isEmpty()) {
            pageBuffers.computeIfAbsent(page, k -> new StringBuilder())
                    .append(trimmed)
                    .append("\n\n");
        }
        paragraphText.setLength(0);
    }

    private static void appendTable(XWPFTable table, StringBuilder target) {
        for (XWPFTableRow row : table.getRows()) {
            List<String> cellTexts = new ArrayList<>();
            for (XWPFTableCell cell : row.getTableCells()) {
                String text = cell.getText();
                if (text != null && !text.isBlank()) {
                    cellTexts.add(text.trim());
                }
            }
            if (!cellTexts.isEmpty()) {
                target.append(String.join(" | ", cellTexts)).append('\n');
            }
        }
        target.append('\n');
    }

    private static boolean hasContent(StringBuilder buffer) {
        return buffer != null && !buffer.toString().isBlank();
    }
}
