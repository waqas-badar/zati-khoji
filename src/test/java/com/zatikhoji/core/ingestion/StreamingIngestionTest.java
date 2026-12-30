package com.zatikhoji.core.ingestion;

import com.zatikhoji.core.config.IngestionConfig;
import com.zatikhoji.core.ingestion.strategy.VideoChunkingStrategy;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

class StreamingIngestionTest {

    @Test
    void appliesTargetedSizeCapsOnlyToPoiAndImageFormats() {
        IngestionConfig defaults = IngestionConfig.defaults();

        assertEquals(IngestionConfig.DEFAULT_MAX_IMAGE_FILE_SIZE_BYTES, defaults.maxFileSizeFor("photo.png"));
        assertEquals(IngestionConfig.DEFAULT_MAX_IMAGE_FILE_SIZE_BYTES, defaults.maxFileSizeFor("scan.tiff"));
        assertEquals(IngestionConfig.DEFAULT_MAX_WORD_FILE_SIZE_BYTES, defaults.maxFileSizeFor("book.docx"));
        assertEquals(IngestionConfig.DEFAULT_MAX_WORD_FILE_SIZE_BYTES, defaults.maxFileSizeFor("legacy.doc"));
        assertEquals(IngestionConfig.DEFAULT_MAX_WORD_FILE_SIZE_BYTES, defaults.maxFileSizeFor("mail.msg"));
        assertEquals(IngestionConfig.DEFAULT_MAX_PRESENTATION_FILE_SIZE_BYTES, defaults.maxFileSizeFor("deck.pptx"));
        assertEquals(IngestionConfig.DEFAULT_MAX_PRESENTATION_FILE_SIZE_BYTES, defaults.maxFileSizeFor("deck.ppt"));

        // Streaming formats are uncapped
        assertEquals(Long.MAX_VALUE, defaults.maxFileSizeFor("report.pdf"));
        assertEquals(Long.MAX_VALUE, defaults.maxFileSizeFor("server.log"));
        assertEquals(Long.MAX_VALUE, defaults.maxFileSizeFor("notes.md"));
        assertEquals(Long.MAX_VALUE, defaults.maxFileSizeFor("podcast.mp3"));
        assertEquals(Long.MAX_VALUE, defaults.maxFileSizeFor("movie.mp4"));
    }

    @Test
    void selectsAdaptiveVideoKeyframeIntervalsByDuration() {
        assertEquals(1.0, VideoChunkingStrategy.keyframeIntervalForDuration(30.0));
        assertEquals(1.0, VideoChunkingStrategy.keyframeIntervalForDuration(60.0));
        assertEquals(5.0, VideoChunkingStrategy.keyframeIntervalForDuration(61.0));
        assertEquals(5.0, VideoChunkingStrategy.keyframeIntervalForDuration(600.0));
        assertEquals(15.0, VideoChunkingStrategy.keyframeIntervalForDuration(1800.0));
        assertEquals(15.0, VideoChunkingStrategy.keyframeIntervalForDuration(3600.0));
        assertEquals(30.0, VideoChunkingStrategy.keyframeIntervalForDuration(7200.0));
        assertEquals(5.0, VideoChunkingStrategy.keyframeIntervalForDuration(-1.0));
    }

    @Test
    void streamsTextChunksAndStopsImmediatelyOnCancellation(@TempDir Path tempDir) throws Exception {
        Path largeTxt = tempDir.resolve("stream.txt");
        StringBuilder sb = new StringBuilder();
        for (int i = 0; i < 400; i++) {
            sb.append("Paragraph ").append(i).append(": Zati Khoji streams large documents in constant memory.\n\n");
        }
        Files.writeString(largeTxt, sb.toString(), StandardCharsets.UTF_8);

        IngestionConfig config = new IngestionConfig(
                IngestionConfig.DEFAULT_SUPPORTED_EXTENSIONS,
                IngestionConfig.DEFAULT_MAX_FILE_SIZE_BYTES,
                300,
                50,
                IngestionConfig.DEFAULT_EXCLUDED_DIRECTORY_NAMES
        );
        FileMetadata metadata = new FileMetadata(
                largeTxt, tempDir, Files.size(largeTxt), Files.getLastModifiedTime(largeTxt).toMillis(), "abc");

        DocumentProcessor processor = new DocumentProcessor(config);
        List<DocumentChunk> received = new ArrayList<>();
        AtomicBoolean cancelled = new AtomicBoolean(false);

        int emitted = processor.processStreaming(metadata, cancelled::get, chunk -> {
            received.add(chunk);
            if (received.size() >= 3) {
                cancelled.set(true);
            }
        });

        assertEquals(3, emitted);
        assertEquals(3, received.size());
    }

    @Test
    void fileScannerReportsOversizedFilesInScanResult(@TempDir Path tempDir) throws Exception {
        Path small = tempDir.resolve("ok.txt");
        Path big = tempDir.resolve("big.txt");
        Files.writeString(small, "hello", StandardCharsets.UTF_8);
        Files.write(big, new byte[500]);

        IngestionConfig tightConfig = new IngestionConfig(
                IngestionConfig.DEFAULT_SUPPORTED_EXTENSIONS,
                100L,
                IngestionConfig.DEFAULT_CHUNK_SIZE,
                IngestionConfig.DEFAULT_CHUNK_OVERLAP,
                IngestionConfig.DEFAULT_EXCLUDED_DIRECTORY_NAMES
        );

        FileScanner.ScanResult result = new FileScanner().scanWithDetails(tempDir, tightConfig, () -> false);
        assertEquals(1, result.files().size());
        assertEquals(1, result.skippedOversized().size());
        assertTrue(result.skippedOversized().get(0).filePath().endsWith("big.txt"));
    }
}
