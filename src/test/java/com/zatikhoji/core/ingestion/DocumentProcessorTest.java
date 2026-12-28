package com.zatikhoji.core.ingestion;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.util.FileHashUtil;
import javax.sound.sampled.AudioFileFormat;
import javax.sound.sampled.AudioFormat;
import javax.sound.sampled.AudioInputStream;
import javax.sound.sampled.AudioSystem;
import java.io.ByteArrayInputStream;
import org.apache.pdfbox.pdmodel.PDDocument;
import org.apache.pdfbox.pdmodel.PDPage;
import org.apache.pdfbox.pdmodel.PDPageContentStream;
import org.apache.pdfbox.pdmodel.font.PDType1Font;
import org.apache.pdfbox.pdmodel.font.Standard14Fonts;
import org.apache.poi.xslf.usermodel.XMLSlideShow;
import org.apache.poi.xslf.usermodel.XSLFSlide;
import org.apache.poi.xslf.usermodel.XSLFTextBox;
import org.apache.poi.xwpf.usermodel.BreakType;
import org.apache.poi.xwpf.usermodel.XWPFDocument;
import org.apache.poi.xwpf.usermodel.XWPFParagraph;
import org.apache.poi.xwpf.usermodel.XWPFRun;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import javax.imageio.ImageIO;
import java.awt.Color;
import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class DocumentProcessorTest {

    @Test
    void defaultsUseLargerEmbeddingFriendlyChunkWindow() {
        IngestionConfig defaults = IngestionConfig.defaults();
        assertEquals(1200, defaults.chunkSize());
        assertEquals(180, defaults.chunkOverlap());
    }

    @Test
    void parsesAndSplitsTxtFileIntoOverlappingChunks(@TempDir Path tempDir) throws IOException {
        StringBuilder sb = new StringBuilder();
        for (int i = 1; i <= 15; i++) {
            sb.append("Sentence number ")
                    .append(i)
                    .append(" describes local semantic search in Zati Khoji with privacy first. ");
        }
        Path txtFile = Files.writeString(tempDir.resolve("article.txt"), sb.toString());
        FileMetadata metadata = buildMetadata(txtFile, tempDir);

        IngestionConfig config = new IngestionConfig(
                IngestionConfig.DEFAULT_SUPPORTED_EXTENSIONS,
                IngestionConfig.DEFAULT_MAX_FILE_SIZE_BYTES,
                200,
                50,
                IngestionConfig.DEFAULT_EXCLUDED_DIRECTORY_NAMES
        );
        DocumentProcessor processor = new DocumentProcessor(config);

        List<DocumentChunk> chunks = processor.process(metadata);

        assertTrue(chunks.size() >= 2, "Expected text to be split into multiple chunks");
        for (int i = 0; i < chunks.size(); i++) {
            DocumentChunk chunk = chunks.get(i);
            assertEquals(i, chunk.chunkIndex());
            assertEquals(txtFile, chunk.filePath());
            assertEquals(tempDir, chunk.rootPath());
            assertEquals(metadata.fileSize(), chunk.fileSize());
            assertEquals(metadata.lastModifiedMillis(), chunk.lastModifiedMillis());
            assertEquals(metadata.sha256Hash(), chunk.sha256Hash());
            assertFalse(chunk.content().isBlank());
        }

        String first = chunks.get(0).content();
        String second = chunks.get(1).content();
        String tailOfFirst = first.substring(Math.max(0, first.length() - 25)).trim();
        assertTrue(second.contains(tailOfFirst),
                "Expected second chunk to overlap with tail of first chunk");
    }

    @Test
    void parsesMarkdownFileByHeadings(@TempDir Path tempDir) throws IOException {
        String markdown = """
                # Zati Khoji Architecture

                Zati Khoji indexes local documents completely offline using ONNX Runtime embeddings.

                ## Hybrid Search

                Apache Lucene combines BM25 keyword search with cosine vector search using RRF.
                """;
        Path mdFile = Files.writeString(tempDir.resolve("design.md"), markdown);
        FileMetadata metadata = buildMetadata(mdFile, tempDir);

        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(2, chunks.size());
        assertEquals("Zati Khoji Architecture", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).content().contains("ONNX Runtime"));
        assertEquals("Hybrid Search", chunks.get(1).locationLabel());
        assertTrue(chunks.get(1).content().contains("Apache Lucene"));
    }

    @Test
    void parsesPdfFilePageByPageWithPageLocationLabels(@TempDir Path tempDir) throws IOException {
        Path pdfFile = tempDir.resolve("guide.pdf");
        try (PDDocument pdf = new PDDocument()) {
            addPdfPage(pdf, "Introduction to distributed notification systems and queuing.");
            addPdfPage(pdf, "Rate limiting and retry queues protect downstream push providers.");
            pdf.save(pdfFile.toFile());
        }

        FileMetadata metadata = buildMetadata(pdfFile, tempDir);
        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(2, chunks.size());
        assertEquals("Page 1", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).content().contains("distributed notification systems"));
        assertEquals("Page 2", chunks.get(1).locationLabel());
        assertTrue(chunks.get(1).content().contains("Rate limiting and retry queues"));
    }

    @Test
    void parsesWordDocxFilePageByPageWithPageLocationLabels(@TempDir Path tempDir) throws IOException {
        Path docxFile = tempDir.resolve("report.docx");
        try (XWPFDocument doc = new XWPFDocument();
             OutputStream out = Files.newOutputStream(docxFile)) {
            XWPFParagraph p1 = doc.createParagraph();
            XWPFRun r1 = p1.createRun();
            r1.setText("Executive summary covering local privacy-first search architecture.");
            r1.addBreak(BreakType.PAGE);

            XWPFParagraph p2 = doc.createParagraph();
            XWPFRun r2 = p2.createRun();
            r2.setText("Appendix detailing Lucene vector storage benchmarks and memory limits.");

            doc.write(out);
        }

        FileMetadata metadata = buildMetadata(docxFile, tempDir);
        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(2, chunks.size());
        assertEquals("Page 1", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).content().contains("Executive summary"));
        assertEquals("Page 2", chunks.get(1).locationLabel());
        assertTrue(chunks.get(1).content().contains("Lucene vector storage benchmarks"));
    }

    @Test
    void parsesPowerPointPptxSlideBySlide(@TempDir Path tempDir) throws IOException {
        Path pptxFile = tempDir.resolve("deck.pptx");
        try (XMLSlideShow pptx = new XMLSlideShow();
             OutputStream out = Files.newOutputStream(pptxFile)) {
            XSLFSlide slide1 = pptx.createSlide();
            XSLFTextBox box1 = slide1.createTextBox();
            box1.setText("Scaling Notification Systems: Architecture Overview");

            XSLFSlide slide2 = pptx.createSlide();
            XSLFTextBox box2 = slide2.createTextBox();
            box2.setText("Rate Limiting, Retries, and Dead Letter Queues");

            pptx.write(out);
        }

        FileMetadata metadata = buildMetadata(pptxFile, tempDir);
        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(2, chunks.size());
        assertEquals("Slide 1", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).content().contains("Architecture Overview"));
        assertEquals("Slide 2", chunks.get(1).locationLabel());
        assertTrue(chunks.get(1).content().contains("Dead Letter Queues"));
    }

    @Test
    void parsesEmlEmailPreservingHeadersAndBody(@TempDir Path tempDir) throws IOException {
        String eml = """
                From: xyz@abc.com
                To: buyer@example.com
                Subject: Pricing Quote for Q4 Order
                Date: Wed, 24 Dec 2026 10:00:00 +0000
                Content-Type: text/plain; charset=UTF-8

                Hello, please find our updated pricing estimate for 500 enterprise licenses.
                """;
        Path emlFile = Files.writeString(tempDir.resolve("quote.eml"), eml);
        FileMetadata metadata = buildMetadata(emlFile, tempDir);

        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(1, chunks.size());
        assertEquals("Subject: Pricing Quote for Q4 Order", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).content().contains("xyz@abc.com"));
        assertTrue(chunks.get(0).content().contains("updated pricing estimate"));
    }

    @Test
    void parsesMboxArchiveIntoPerMessageChunks(@TempDir Path tempDir) throws IOException {
        String mbox = """
                From xyz@abc.com Wed Dec 24 10:00:00 2026
                From: xyz@abc.com
                Subject: First Quote
                Content-Type: text/plain; charset=UTF-8

                First proposal details for website hosting.

                From support@vendor.com Wed Dec 24 11:00:00 2026
                From: support@vendor.com
                Subject: Renewal Notice
                Content-Type: text/plain; charset=UTF-8

                Your annual domain renewal is due next week.
                """;
        Path mboxFile = Files.writeString(tempDir.resolve("archive.mbox"), mbox);
        FileMetadata metadata = buildMetadata(mboxFile, tempDir);

        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(2, chunks.size());
        assertEquals("Subject: First Quote", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).content().contains("xyz@abc.com"));
        assertEquals("Subject: Renewal Notice", chunks.get(1).locationLabel());
        assertTrue(chunks.get(1).content().contains("support@vendor.com"));
    }

    @Test
    void processesStandaloneImageFileAsImageChunk(@TempDir Path tempDir) throws IOException {
        BufferedImage img = new BufferedImage(32, 32, BufferedImage.TYPE_INT_RGB);
        Graphics2D g = img.createGraphics();
        g.setColor(Color.BLUE);
        g.fillRect(0, 0, 32, 32);
        g.dispose();

        Path pngFile = tempDir.resolve("architecture_diagram.png");
        ImageIO.write(img, "png", pngFile.toFile());

        FileMetadata metadata = buildMetadata(pngFile, tempDir);
        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(1, chunks.size());
        assertEquals(ChunkModality.IMAGE, chunks.get(0).modality());
        assertEquals("Image", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).content().contains("architecture diagram.png"));
    }

    @Test
    void rendersScannedImageOnlyPdfPageForVisionEmbedding(@TempDir Path tempDir) throws IOException {
        Path scannedPdf = tempDir.resolve("scanned-receipt.pdf");
        try (PDDocument pdf = new PDDocument()) {
            PDPage page = new PDPage();
            pdf.addPage(page);
            // No selectable text — draw a visual box to simulate an image-only scanned page
            try (PDPageContentStream cs = new PDPageContentStream(pdf, page)) {
                cs.addRect(50, 600, 200, 100);
                cs.stroke();
            }
            pdf.save(scannedPdf.toFile());
        }

        FileMetadata metadata = buildMetadata(scannedPdf, tempDir);
        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(1, chunks.size());
        assertEquals(ChunkModality.IMAGE, chunks.get(0).modality());
        assertEquals("Page 1 (Scanned)", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).imageContent() != null && chunks.get(0).imageContent().getWidth() > 0);
    }

    @Test
    void processesWavAudioFileIntoTimestampedAudioChunks(@TempDir Path tempDir) throws IOException {
        Path wavFile = tempDir.resolve("voice_memo.wav");
        int sampleRate = 16_000;
        byte[] pcmBytes = new byte[sampleRate * 2]; // 1 second
        AudioFormat format = new AudioFormat(sampleRate, 16, 1, true, false);
        try (AudioInputStream ais = new AudioInputStream(
                new ByteArrayInputStream(pcmBytes), format, sampleRate)) {
            AudioSystem.write(ais, AudioFileFormat.Type.WAVE, wavFile.toFile());
        }

        FileMetadata metadata = buildMetadata(wavFile, tempDir);
        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());
        List<DocumentChunk> chunks = processor.process(metadata);

        assertEquals(1, chunks.size());
        assertEquals(ChunkModality.AUDIO, chunks.get(0).modality());
        assertEquals("00:00 \u2013 00:01", chunks.get(0).locationLabel());
        assertTrue(chunks.get(0).audioPcm16k() != null && chunks.get(0).audioPcm16k().length == sampleRate);
    }

    @Test
    void returnsEmptyListGracefullyForEmptyOrUnreadableFiles(@TempDir Path tempDir) throws IOException {
        Path emptyFile = Files.writeString(tempDir.resolve("empty.txt"), "");
        FileMetadata emptyMetadata = buildMetadata(emptyFile, tempDir);

        Path missingFile = tempDir.resolve("does-not-exist.txt");
        FileMetadata missingMetadata = new FileMetadata(missingFile, tempDir, 0L, 0L, null);

        DocumentProcessor processor = new DocumentProcessor(IngestionConfig.defaults());

        assertTrue(processor.process(emptyMetadata).isEmpty(), "Empty file should return empty chunk list");
        assertTrue(processor.process(missingMetadata).isEmpty(), "Missing file should return empty chunk list");
    }

    private static FileMetadata buildMetadata(Path file, Path root) throws IOException {
        return new FileMetadata(
                file,
                root,
                Files.size(file),
                Files.getLastModifiedTime(file).toMillis(),
                FileHashUtil.sha256(file)
        );
    }

    private static void addPdfPage(PDDocument pdf, String text) throws IOException {
        PDPage page = new PDPage();
        pdf.addPage(page);
        try (PDPageContentStream content = new PDPageContentStream(pdf, page)) {
            content.beginText();
            content.setFont(new PDType1Font(Standard14Fonts.FontName.HELVETICA), 12);
            content.newLineAtOffset(50, 700);
            content.showText(text);
            content.endText();
        }
    }
}
