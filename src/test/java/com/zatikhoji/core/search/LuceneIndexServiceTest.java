package com.zatikhoji.core.search;

import com.zatikhoji.core.embedding.EmbeddingService;
import com.zatikhoji.core.embedding.TestEmbeddingService;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.nio.file.Path;
import java.time.Duration;
import java.time.Instant;
import java.util.HashSet;
import java.util.List;
import java.util.Optional;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

class LuceneIndexServiceTest {

    private static EmbeddingService embeddingService;

    @BeforeAll
    static void initEmbeddingModel() {
        embeddingService = new TestEmbeddingService();
    }

    @Test
    void keywordSearchFindsExactTermsAndHandlesSpecialCharacters(@TempDir Path indexDir) throws IOException {
        Path root = indexDir.resolve("docs");
        Path cppFile = root.resolve("cpp-notes.txt");
        Path configFile = root.resolve("config.txt");

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("c1", cppFile, root,
                        "Modern C++ smart pointers and RAII memory management.", 0, 54L, 1_000L, "hash1"),
                new DocumentChunk("c2", configFile, root,
                        "Configuration entry foo:bar controls local cache behavior.", 0, 58L, 2_000L, "hash2")
        );

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            List<SearchResult> cppHits = service.search("C++", 5, SearchMode.KEYWORD, embeddingService);
            assertFalse(cppHits.isEmpty(), "Should find C++ without ParseException");
            assertEquals("c1", cppHits.get(0).chunkId());
            assertEquals(SearchMode.KEYWORD, cppHits.get(0).mode());

            List<SearchResult> colonHits = service.search("foo:bar", 5, SearchMode.KEYWORD, embeddingService);
            assertFalse(colonHits.isEmpty(), "Should safely escape colon in foo:bar");
            assertEquals("c2", colonHits.get(0).chunkId());
        }
    }

    @Test
    void semanticSearchRanksConceptuallyRelatedContentHigher(@TempDir Path indexDir) throws IOException {
        Path root = indexDir.resolve("docs");
        Path astronomyFile = root.resolve("space.txt");
        Path cookingFile = root.resolve("pasta.txt");

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("space-0", astronomyFile, root,
                        "Planets orbit stars in galaxies across the vast universe and outer space.",
                        0, 72L, 1_000L, "hash-space"),
                new DocumentChunk("pasta-0", cookingFile, root,
                        "Boil salted water, cook spaghetti al dente, and toss with tomato basil sauce.",
                        0, 78L, 1_000L, "hash-pasta")
        );

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            List<SearchResult> results = service.search(
                    "planets stars galaxies universe space", 2, SearchMode.SEMANTIC, embeddingService);

            assertEquals(1, results.size(), "Unrelated pasta chunk should be filtered out by relevance threshold");
            assertEquals("space-0", results.get(0).chunkId(),
                    "Conceptually related astronomy chunk should rank first");
            assertEquals(SearchMode.SEMANTIC, results.get(0).mode());
        }
    }

    @Test
    void hybridSearchCombinesAndDeduplicatesViaRrf(@TempDir Path indexDir) throws IOException {
        Path root = indexDir.resolve("docs");
        Path fileA = root.resolve("lucene.txt");
        Path fileB = root.resolve("privacy.txt");
        Path fileC = root.resolve("gardening.txt");

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("a-0", fileA, root,
                        "Apache Lucene hybrid search combines BM25 keyword scoring with cosine vector similarity.",
                        0, 89L, 1_000L, "hash-a"),
                new DocumentChunk("b-0", fileB, root,
                        "Local desktop search keeps private personal documents offline without cloud uploads.",
                        0, 85L, 1_000L, "hash-b"),
                new DocumentChunk("c-0", fileC, root,
                        "Watering roses in early morning prevents fungal leaf diseases in summer gardens.",
                        0, 81L, 1_000L, "hash-c")
        );

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            List<SearchResult> results = service.search(
                    "Lucene BM25 vector similarity", 3, SearchMode.HYBRID, embeddingService);

            assertFalse(results.isEmpty());
            assertEquals("a-0", results.get(0).chunkId(),
                    "Chunk matching both keyword and semantic queries should rank #1 under RRF");
            assertEquals(SearchMode.HYBRID, results.get(0).mode());

            Set<String> seenIds = new HashSet<>();
            for (SearchResult r : results) {
                assertTrue(seenIds.add(r.chunkId()), "Hybrid results must be deduplicated by chunkId");
            }
        }
    }

    @Test
    void deleteFileDeleteRootAndMetadataLookupWorkAccurately(@TempDir Path indexDir) throws IOException {
        Path root1 = indexDir.resolve("root1").toAbsolutePath().normalize();
        Path root2 = indexDir.resolve("root2").toAbsolutePath().normalize();
        Path file1 = root1.resolve("alpha.txt");
        Path file2 = root1.resolve("beta.txt");
        Path file3 = root2.resolve("gamma.txt");

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("f1#0", file1, root1, "Alpha document part one.", 0, 100L, 1111L, "sha-alpha"),
                new DocumentChunk("f1#1", file1, root1, "Alpha document part two.", 1, 100L, 1111L, "sha-alpha"),
                new DocumentChunk("f2#0", file2, root1, "Beta document content.", 0, 200L, 2222L, "sha-beta"),
                new DocumentChunk("f3#0", file3, root2, "Gamma document content.", 0, 300L, 3333L, "sha-gamma")
        );

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            Optional<FileMetadata> meta1 = service.getIndexedFileMetadata(file1);
            assertTrue(meta1.isPresent());
            assertEquals(100L, meta1.get().fileSize());
            assertEquals(1111L, meta1.get().lastModifiedMillis());
            assertEquals("sha-alpha", meta1.get().sha256Hash());
            assertEquals(root1, meta1.get().rootPath());

            // Delete single file
            service.deleteFile(file1);
            service.commit();
            assertTrue(service.getIndexedFileMetadata(file1).isEmpty());
            assertTrue(service.getIndexedFileMetadata(file2).isPresent());
            assertTrue(service.search("Alpha", 5, SearchMode.KEYWORD, embeddingService).isEmpty());

            // Delete entire root1
            service.deleteRoot(root1);
            service.commit();
            assertTrue(service.getIndexedFileMetadata(file2).isEmpty());
            assertTrue(service.getIndexedFileMetadata(file3).isPresent());
        }
    }

    @Test
    void searchesByFileNameEvenWhenTermsAreNotInBody(@TempDir Path indexDir) throws IOException {
        Path root = indexDir.resolve("books");
        Path bookFile = root.resolve("Alex_Xu-System-Design-Interview.pdf");
        Path otherFile = root.resolve("grocery_list.txt");

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("b1", bookFile, root,
                        "Chapter 1 discusses load balancers and horizontal scaling.",
                        0, 60L, 1_000L, "hash-b1", "Page 1"),
                new DocumentChunk("g1", otherFile, root,
                        "Milk, eggs, bread, coffee beans.",
                        0, 32L, 1_000L, "hash-g1")
        );

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            List<SearchResult> hits = service.search("Alex Xu", 5, SearchMode.HYBRID, embeddingService);
            assertFalse(hits.isEmpty());
            assertEquals(bookFile.toAbsolutePath().normalize(), hits.get(0).filePath());
        }
    }

    @Test
    void groupsMultipleMatchingChunksByFile(@TempDir Path indexDir) throws IOException {
        Path root = indexDir.resolve("docs");
        Path bigBook = root.resolve("system-design.pdf");
        Path shortNote = root.resolve("notification-checklist.txt");

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("book#0", bigBook, root,
                        "Notification system architecture uses message queues for scaling.",
                        0, 500L, 1_000L, "h1", "Page 10"),
                new DocumentChunk("book#1", bigBook, root,
                        "Notification servers apply rate limiting and retry queues.",
                        1, 500L, 1_000L, "h1", "Page 12"),
                new DocumentChunk("note#0", shortNote, root,
                        "Checklist for scaling push notification delivery reliably.",
                        0, 120L, 1_000L, "h2")
        );

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            List<GroupedSearchResult> groups = service.searchGrouped(
                    "scaling notification system", 5, SearchMode.HYBRID, SearchFilter.none(), embeddingService);

            assertEquals(2, groups.size(), "Three chunks across two files should produce two file groups");
            GroupedSearchResult bookGroup = groups.stream()
                    .filter(g -> g.filePath().equals(bigBook.toAbsolutePath().normalize()))
                    .findFirst()
                    .orElseThrow();
            assertEquals(2, bookGroup.matchCount());
            assertEquals("Page 10", bookGroup.bestMatch().locationLabel());
        }
    }

    @Test
    void dateFilterRestrictsResultsAcrossKeywordSemanticAndHybridModes(@TempDir Path indexDir) throws IOException {
        Path root = indexDir.resolve("docs");
        Path recentFile = root.resolve("recent-architecture.txt");
        Path oldFile = root.resolve("legacy-architecture.txt");

        Instant now = Instant.now();
        long twoDaysAgo = now.minus(Duration.ofDays(2)).toEpochMilli();
        long sixtyDaysAgo = now.minus(Duration.ofDays(60)).toEpochMilli();

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("recent#0", recentFile, root,
                        "Distributed caching strategy for high-throughput web APIs.",
                        0, 60L, twoDaysAgo, "h-recent"),
                new DocumentChunk("old#0", oldFile, root,
                        "Distributed caching strategy for high-throughput web APIs.",
                        0, 60L, sixtyDaysAgo, "h-old")
        );

        SearchFilter last7Days = SearchFilter.fromDateFilter(DateFilter.LAST_7_DAYS, now);

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            for (SearchMode mode : SearchMode.values()) {
                List<SearchResult> filtered = service.search(
                        "distributed caching web APIs", 5, mode, last7Days, embeddingService);
                assertEquals(1, filtered.size(), "Only recent file should match LAST_7_DAYS in mode " + mode);
                assertEquals(recentFile.toAbsolutePath().normalize(), filtered.get(0).filePath());
            }
        }
    }

    @Test
    void multilingualAnalyzerNormalizesAccentsAndArabicUrduVariants(@TempDir Path indexDir) throws IOException {
        Path root = indexDir.resolve("multilingual");
        Path frenchFile = root.resolve("menu.txt");
        Path urduFile = root.resolve("notes-ur.txt");

        List<DocumentChunk> chunks = List.of(
                new DocumentChunk("fr#0", frenchFile, root,
                        "Le café résumé est prêt pour la réunion.",
                        0, 45L, 1_000L, "h-fr"),
                new DocumentChunk("ur#0", urduFile, root,
                        "یہ میری کتاب ہے اور نظام کی تفصیلات موجود ہیں۔",
                        0, 60L, 1_000L, "h-ur")
        );

        try (LuceneIndexService service = new LuceneIndexService(indexDir.resolve("lucene"))) {
            service.indexChunks(chunks, embeddingService);
            service.commit();

            // Unaccented Latin query matches accented French text
            List<SearchResult> frenchHits = service.search("cafe resume", 5, SearchMode.KEYWORD, embeddingService);
            assertEquals(1, frenchHits.size());
            assertEquals("fr#0", frenchHits.get(0).chunkId());

            // Arabic Kaf (ك) query matches Urdu Keheh (ک) text
            List<SearchResult> urduHits = service.search("كتاب", 5, SearchMode.KEYWORD, embeddingService);
            assertEquals(1, urduHits.size());
            assertEquals("ur#0", urduHits.get(0).chunkId());
        }
    }
}
