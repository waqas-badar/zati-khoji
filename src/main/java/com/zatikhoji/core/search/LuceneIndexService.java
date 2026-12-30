package com.zatikhoji.core.search;

import com.zatikhoji.core.embedding.EmbeddingService;
import com.zatikhoji.core.ingestion.ChunkModality;
import com.zatikhoji.core.ingestion.DocumentChunk;
import com.zatikhoji.core.ingestion.FileMetadata;
import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.document.Document;
import org.apache.lucene.document.Field;
import org.apache.lucene.document.KnnFloatVectorField;
import org.apache.lucene.document.LongPoint;
import org.apache.lucene.document.StoredField;
import org.apache.lucene.document.StringField;
import org.apache.lucene.document.TextField;
import org.apache.lucene.index.IndexWriter;
import org.apache.lucene.index.IndexWriterConfig;
import org.apache.lucene.index.StoredFields;
import org.apache.lucene.index.Term;
import org.apache.lucene.index.VectorSimilarityFunction;
import org.apache.lucene.queryparser.classic.MultiFieldQueryParser;
import org.apache.lucene.queryparser.classic.ParseException;
import org.apache.lucene.queryparser.classic.QueryParser;
import org.apache.lucene.search.BooleanClause;
import org.apache.lucene.search.BooleanQuery;
import org.apache.lucene.search.IndexSearcher;
import org.apache.lucene.search.KnnFloatVectorQuery;
import org.apache.lucene.search.Query;
import org.apache.lucene.search.ScoreDoc;
import org.apache.lucene.search.SearcherManager;
import org.apache.lucene.search.TermQuery;
import org.apache.lucene.search.TopDocs;
import org.apache.lucene.store.Directory;
import org.apache.lucene.store.FSDirectory;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Optional;
import java.util.Set;

/**
 * Persistent Apache Lucene index and hybrid (BM25 + KNN cosine vector + RRF) search engine.
 */
public class LuceneIndexService implements AutoCloseable {

    private static final Logger LOGGER = LoggerFactory.getLogger(LuceneIndexService.class);

    public static final String FIELD_CHUNK_ID = "chunkId";
    public static final String FIELD_FILE_PATH = "filePath";
    public static final String FIELD_FILE_NAME = "fileName";
    public static final String FIELD_ROOT_PATH = "rootPath";
    public static final String FIELD_FILE_SIZE = "fileSize";
    public static final String FIELD_LAST_MODIFIED = "lastModifiedMillis";
    public static final String FIELD_SHA256 = "sha256Hash";
    public static final String FIELD_CHUNK_INDEX = "chunkIndex";
    public static final String FIELD_LOCATION_LABEL = "locationLabel";
    public static final String FIELD_CONTENT = "content";
    public static final String FIELD_EMBEDDING = "embedding";

    private static final Map<String, Float> KEYWORD_FIELD_BOOSTS = Map.of(
            FIELD_CONTENT, 1.0f,
            FIELD_FILE_NAME, 2.5f
    );

    private static final float RRF_K = 60.0f;
    private static final int MAX_SNIPPET_LENGTH = 240;
    private static final int MAX_MATCHES_PER_FILE = 10;

    private final Directory directory;
    private final Analyzer analyzer;
    private final IndexWriter indexWriter;
    private final SearcherManager searcherManager;

    public LuceneIndexService(Path indexDir) throws IOException {
        this(openFsDirectory(indexDir));
    }

    public LuceneIndexService(Directory directory) throws IOException {
        this.directory = Objects.requireNonNull(directory, "directory must not be null");
        this.analyzer = new MultilingualAnalyzer();
        IndexWriterConfig writerConfig = new IndexWriterConfig(this.analyzer);
        writerConfig.setOpenMode(IndexWriterConfig.OpenMode.CREATE_OR_APPEND);
        this.indexWriter = new IndexWriter(this.directory, writerConfig);
        this.searcherManager = new SearcherManager(this.indexWriter, null);
    }

    private static Directory openFsDirectory(Path indexDir) throws IOException {
        Objects.requireNonNull(indexDir, "indexDir must not be null");
        Files.createDirectories(indexDir);
        return FSDirectory.open(indexDir);
    }

    /**
     * Embeds each chunk and writes/updates it in the Lucene index.
     */
    public void indexChunks(List<DocumentChunk> chunks, EmbeddingService embeddingService) throws IOException {
        Objects.requireNonNull(chunks, "chunks must not be null");
        Objects.requireNonNull(embeddingService, "embeddingService must not be null");

        if (chunks.isEmpty()) {
            return;
        }

        int expectedDimensions = embeddingService.dimensions();
        List<DocumentChunk> textBatch = new ArrayList<>();

        for (DocumentChunk chunk : chunks) {
            Objects.requireNonNull(chunk, "chunk must not be null");
            if (isTextEmbeddingChunk(chunk, embeddingService)) {
                textBatch.add(chunk);
                if (textBatch.size() >= 8) {
                    flushTextBatch(textBatch, embeddingService, expectedDimensions);
                    textBatch.clear();
                }
            } else {
                if (!textBatch.isEmpty()) {
                    flushTextBatch(textBatch, embeddingService, expectedDimensions);
                    textBatch.clear();
                }
                float[] vector = embedNonTextChunk(chunk, embeddingService);
                writeChunkDocument(chunk, vector, expectedDimensions);
            }
        }

        if (!textBatch.isEmpty()) {
            flushTextBatch(textBatch, embeddingService, expectedDimensions);
            textBatch.clear();
        }
    }

    private static boolean isTextEmbeddingChunk(DocumentChunk chunk, EmbeddingService embeddingService) {
        if (chunk.modality() == ChunkModality.IMAGE && embeddingService.supportsVision()) {
            return false;
        }
        if (chunk.modality() == ChunkModality.AUDIO
                && embeddingService.supportsAudio()
                && chunk.audioPcm16k() != null) {
            return false;
        }
        if (chunk.modality() == ChunkModality.VIDEO
                && embeddingService.supportsVision()
                && chunk.videoFrames() != null
                && !chunk.videoFrames().isEmpty()) {
            return false;
        }
        return true;
    }

    private float[] embedNonTextChunk(DocumentChunk chunk, EmbeddingService embeddingService) throws IOException {
        if (chunk.modality() == ChunkModality.IMAGE && embeddingService.supportsVision()) {
            return chunk.imageContent() != null
                    ? embeddingService.embedImage(chunk.imageContent())
                    : embeddingService.embedImage(chunk.filePath());
        }
        if (chunk.modality() == ChunkModality.AUDIO
                && embeddingService.supportsAudio()
                && chunk.audioPcm16k() != null) {
            return embeddingService.embedAudio(chunk.audioPcm16k());
        }
        return embeddingService.embedVideo(chunk.videoFrames());
    }

    private void flushTextBatch(
            List<DocumentChunk> batch,
            EmbeddingService embeddingService,
            int expectedDimensions
    ) throws IOException {
        List<String> titles = new ArrayList<>(batch.size());
        List<String> contents = new ArrayList<>(batch.size());
        for (DocumentChunk chunk : batch) {
            String docTitle = chunk.filePath().getFileName() != null
                    ? chunk.filePath().getFileName().toString()
                    : null;
            titles.add(docTitle);
            contents.add(chunk.content());
        }
        List<float[]> vectors = embeddingService.embedDocumentsBatch(titles, contents);
        if (vectors == null || vectors.size() != batch.size()) {
            throw new IllegalStateException("Batch embedding returned mismatched vector count");
        }
        for (int i = 0; i < batch.size(); i++) {
            writeChunkDocument(batch.get(i), vectors.get(i), expectedDimensions);
        }
    }

    private void writeChunkDocument(DocumentChunk chunk, float[] vector, int expectedDimensions) throws IOException {
        if (vector == null || vector.length != expectedDimensions) {
            throw new IllegalStateException(
                    "Expected embedding vector of length " + expectedDimensions
                            + " but got " + (vector == null ? "null" : vector.length));
        }

        Document doc = new Document();
        doc.add(new StringField(FIELD_CHUNK_ID, chunk.chunkId(), Field.Store.YES));
        doc.add(new StringField(FIELD_FILE_PATH, normalizePath(chunk.filePath()), Field.Store.YES));
        doc.add(new TextField(FIELD_FILE_NAME, searchableFileName(chunk.filePath()), Field.Store.YES));
        doc.add(new StringField(FIELD_ROOT_PATH, normalizePath(chunk.rootPath()), Field.Store.YES));
        doc.add(new LongPoint(FIELD_FILE_SIZE, chunk.fileSize()));
        doc.add(new StoredField(FIELD_FILE_SIZE, chunk.fileSize()));
        doc.add(new LongPoint(FIELD_LAST_MODIFIED, chunk.lastModifiedMillis()));
        doc.add(new StoredField(FIELD_LAST_MODIFIED, chunk.lastModifiedMillis()));
        if (chunk.sha256Hash() != null) {
            doc.add(new StringField(FIELD_SHA256, chunk.sha256Hash(), Field.Store.YES));
        }
        doc.add(new StoredField(FIELD_CHUNK_INDEX, chunk.chunkIndex()));
        if (chunk.locationLabel() != null) {
            doc.add(new StoredField(FIELD_LOCATION_LABEL, chunk.locationLabel()));
        }
        doc.add(new TextField(FIELD_CONTENT, chunk.content(), Field.Store.YES));
        doc.add(new KnnFloatVectorField(FIELD_EMBEDDING, vector, VectorSimilarityFunction.COSINE));

        indexWriter.updateDocument(new Term(FIELD_CHUNK_ID, chunk.chunkId()), doc);
    }

    /**
     * Removes all indexed chunks belonging to {@code filePath}.
     */
    public void deleteFile(Path filePath) throws IOException {
        Objects.requireNonNull(filePath, "filePath must not be null");
        indexWriter.deleteDocuments(new Term(FIELD_FILE_PATH, normalizePath(filePath)));
    }

    /**
     * Removes all indexed chunks belonging to {@code rootPath}.
     */
    public void deleteRoot(Path rootPath) throws IOException {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        indexWriter.deleteDocuments(new Term(FIELD_ROOT_PATH, normalizePath(rootPath)));
    }

    /**
     * Looks up previously indexed file metadata for fast-path change detection.
     */
    public Optional<FileMetadata> getIndexedFileMetadata(Path filePath) throws IOException {
        Objects.requireNonNull(filePath, "filePath must not be null");
        searcherManager.maybeRefreshBlocking();
        IndexSearcher searcher = searcherManager.acquire();
        try {
            Query query = new TermQuery(new Term(FIELD_FILE_PATH, normalizePath(filePath)));
            TopDocs topDocs = searcher.search(query, 1);
            if (topDocs.scoreDocs.length == 0) {
                return Optional.empty();
            }
            Document doc = searcher.storedFields().document(topDocs.scoreDocs[0].doc);
            return Optional.of(new FileMetadata(
                    Path.of(doc.get(FIELD_FILE_PATH)),
                    Path.of(doc.get(FIELD_ROOT_PATH)),
                    doc.getField(FIELD_FILE_SIZE).numericValue().longValue(),
                    doc.getField(FIELD_LAST_MODIFIED).numericValue().longValue(),
                    doc.get(FIELD_SHA256)
            ));
        } finally {
            searcherManager.release(searcher);
        }
    }

    /**
     * Returns the set of distinct file paths currently indexed under {@code rootPath}.
     */
    public Set<Path> getIndexedFilePathsForRoot(Path rootPath) throws IOException {
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        searcherManager.maybeRefreshBlocking();
        IndexSearcher searcher = searcherManager.acquire();
        try {
            int maxDocs = Math.max(1, searcher.getIndexReader().numDocs());
            Query query = new TermQuery(new Term(FIELD_ROOT_PATH, normalizePath(rootPath)));
            TopDocs topDocs = searcher.search(query, maxDocs);
            StoredFields storedFields = searcher.storedFields();
            Set<Path> paths = new HashSet<>();
            for (ScoreDoc scoreDoc : topDocs.scoreDocs) {
                Document doc = storedFields.document(scoreDoc.doc, Set.of(FIELD_FILE_PATH));
                String storedPath = doc.get(FIELD_FILE_PATH);
                if (storedPath != null) {
                    paths.add(Path.of(storedPath));
                }
            }
            return paths;
        } finally {
            searcherManager.release(searcher);
        }
    }

    /**
     * Commits pending writes to disk and refreshes readers.
     */
    public void commit() throws IOException {
        indexWriter.commit();
        searcherManager.maybeRefreshBlocking();
    }

    /**
     * Searches the index using {@code KEYWORD}, {@code SEMANTIC}, or {@code HYBRID} (RRF) mode.
     */
    public List<SearchResult> search(
            String query,
            int topK,
            SearchMode mode,
            EmbeddingService embeddingService
    ) throws IOException {
        return search(query, topK, mode, SearchFilter.none(), embeddingService);
    }

    /**
     * Searches the index with optional {@link SearchFilter} criteria (e.g. modification date range).
     */
    public List<SearchResult> search(
            String query,
            int topK,
            SearchMode mode,
            SearchFilter filter,
            EmbeddingService embeddingService
    ) throws IOException {
        Objects.requireNonNull(mode, "mode must not be null");
        if (query == null || query.isBlank() || topK <= 0) {
            return List.of();
        }
        if (mode != SearchMode.KEYWORD) {
            Objects.requireNonNull(embeddingService, "embeddingService must not be null for " + mode + " search");
        }

        SearchFilter effectiveFilter = filter != null ? filter : SearchFilter.none();
        Query filterQuery = buildFilterQuery(effectiveFilter);

        String trimmedQuery = query.trim();
        searcherManager.maybeRefreshBlocking();
        IndexSearcher searcher = searcherManager.acquire();
        try {
            return switch (mode) {
                case KEYWORD -> searchKeyword(searcher, trimmedQuery, topK, filterQuery);
                case SEMANTIC -> searchSemantic(searcher, trimmedQuery, topK, filterQuery, embeddingService);
                case HYBRID -> searchHybrid(searcher, trimmedQuery, topK, filterQuery, embeddingService);
            };
        } finally {
            searcherManager.release(searcher);
        }
    }

    /**
     * Searches the index and groups matching chunks by file so a single large document
     * does not crowd out other matching files.
     */
    public List<GroupedSearchResult> searchGrouped(
            String query,
            int topFiles,
            SearchMode mode,
            SearchFilter filter,
            EmbeddingService embeddingService
    ) throws IOException {
        if (query == null || query.isBlank() || topFiles <= 0) {
            return List.of();
        }

        int candidateChunks = Math.max(topFiles * 5, 50);
        List<SearchResult> rawHits = search(query, candidateChunks, mode, filter, embeddingService);
        if (rawHits.isEmpty()) {
            return List.of();
        }

        Map<Path, List<SearchResult>> byFile = new LinkedHashMap<>();
        for (SearchResult hit : rawHits) {
            List<SearchResult> fileMatches = byFile.computeIfAbsent(hit.filePath(), k -> new ArrayList<>());
            if (fileMatches.size() < MAX_MATCHES_PER_FILE) {
                fileMatches.add(hit);
            }
        }

        return byFile.values().stream()
                .limit(topFiles)
                .map(matches -> {
                    SearchResult best = matches.get(0);
                    return new GroupedSearchResult(best.filePath(), best.rootPath(), best, matches);
                })
                .toList();
    }

    private List<SearchResult> searchKeyword(
            IndexSearcher searcher,
            String queryText,
            int topK,
            Query filterQuery
    ) throws IOException {
        MultiFieldQueryParser parser = new MultiFieldQueryParser(
                new String[]{FIELD_CONTENT, FIELD_FILE_NAME},
                analyzer,
                KEYWORD_FIELD_BOOSTS
        );
        Query parsedQuery;
        try {
            String escaped = QueryParser.escape(queryText);
            if (escaped.isBlank()) {
                return List.of();
            }
            parsedQuery = parser.parse(escaped);
        } catch (ParseException e) {
            LOGGER.warn("Failed to parse keyword query '{}': {}", queryText, e.getMessage());
            return List.of();
        }

        Query finalQuery = parsedQuery;
        if (filterQuery != null) {
            finalQuery = new BooleanQuery.Builder()
                    .add(parsedQuery, BooleanClause.Occur.MUST)
                    .add(filterQuery, BooleanClause.Occur.FILTER)
                    .build();
        }

        TopDocs topDocs = searcher.search(finalQuery, topK);
        return toSearchResults(searcher, topDocs, SearchMode.KEYWORD);
    }

    private List<SearchResult> searchSemantic(
            IndexSearcher searcher,
            String queryText,
            int topK,
            Query filterQuery,
            EmbeddingService embeddingService
    ) throws IOException {
        float[] queryVector = embeddingService.embedQuery(queryText);
        Query knnQuery = filterQuery != null
                ? new KnnFloatVectorQuery(FIELD_EMBEDDING, queryVector, topK, filterQuery)
                : new KnnFloatVectorQuery(FIELD_EMBEDDING, queryVector, topK);
        TopDocs topDocs = searcher.search(knnQuery, topK);
        return filterLowRelevanceSemanticHits(
                toSearchResults(searcher, topDocs, SearchMode.SEMANTIC),
                embeddingService.minSemanticCosine(),
                embeddingService.maxSemanticCosineDrop()
        );
    }

    private static List<SearchResult> filterLowRelevanceSemanticHits(
            List<SearchResult> hits,
            float minRawCosine,
            float maxCosineDrop
    ) {
        if (hits.isEmpty()) {
            return hits;
        }
        float topRawCosine = 2.0f * hits.get(0).score() - 1.0f;
        if (topRawCosine < minRawCosine) {
            return List.of();
        }
        float rawCutoff = Math.max(minRawCosine, topRawCosine - maxCosineDrop);
        float minLuceneScore = 0.5f + 0.5f * rawCutoff;

        return hits.stream()
                .filter(hit -> hit.score() >= minLuceneScore)
                .toList();
    }

    private List<SearchResult> searchHybrid(
            IndexSearcher searcher,
            String queryText,
            int topK,
            Query filterQuery,
            EmbeddingService embeddingService
    ) throws IOException {
        int candidateK = Math.max(topK * 2, topK);
        List<SearchResult> keywordResults = searchKeyword(searcher, queryText, candidateK, filterQuery);
        List<SearchResult> semanticResults = searchSemantic(searcher, queryText, candidateK, filterQuery, embeddingService);

        Map<String, SearchResult> bestCandidateById = new LinkedHashMap<>();
        Map<String, Float> rrfScores = new LinkedHashMap<>();

        accumulateRrf(keywordResults, bestCandidateById, rrfScores);
        accumulateRrf(semanticResults, bestCandidateById, rrfScores);

        return rrfScores.entrySet().stream()
                .sorted(Map.Entry.<String, Float>comparingByValue(Comparator.reverseOrder()))
                .limit(topK)
                .map(entry -> {
                    SearchResult base = bestCandidateById.get(entry.getKey());
                    return new SearchResult(
                            base.chunkId(),
                            base.filePath(),
                            base.rootPath(),
                            base.snippet(),
                            base.chunkIndex(),
                            entry.getValue(),
                            SearchMode.HYBRID,
                            base.locationLabel()
                    );
                })
                .toList();
    }

    private static Query buildFilterQuery(SearchFilter filter) {
        if (filter == null || !filter.hasDateFilter()) {
            return null;
        }
        long min = filter.modifiedAfterMillis() != null ? filter.modifiedAfterMillis() : Long.MIN_VALUE;
        long max = filter.modifiedBeforeMillis() != null ? filter.modifiedBeforeMillis() : Long.MAX_VALUE;
        return LongPoint.newRangeQuery(FIELD_LAST_MODIFIED, min, max);
    }

    private static String searchableFileName(Path filePath) {
        Path fileName = filePath.getFileName();
        if (fileName == null) {
            return "";
        }
        return fileName.toString().replace('_', ' ').replace('-', ' ');
    }

    private static void accumulateRrf(
            List<SearchResult> rankedResults,
            Map<String, SearchResult> bestCandidateById,
            Map<String, Float> rrfScores
    ) {
        for (int i = 0; i < rankedResults.size(); i++) {
            SearchResult result = rankedResults.get(i);
            int rank = i + 1;
            float contribution = 1.0f / (RRF_K + rank);
            bestCandidateById.putIfAbsent(result.chunkId(), result);
            rrfScores.merge(result.chunkId(), contribution, Float::sum);
        }
    }

    private static List<SearchResult> toSearchResults(
            IndexSearcher searcher,
            TopDocs topDocs,
            SearchMode mode
    ) throws IOException {
        StoredFields storedFields = searcher.storedFields();
        List<SearchResult> results = new ArrayList<>(topDocs.scoreDocs.length);
        for (ScoreDoc scoreDoc : topDocs.scoreDocs) {
            Document doc = storedFields.document(scoreDoc.doc);
            String chunkId = doc.get(FIELD_CHUNK_ID);
            Path filePath = Path.of(doc.get(FIELD_FILE_PATH));
            Path rootPath = Path.of(doc.get(FIELD_ROOT_PATH));
            int chunkIndex = doc.getField(FIELD_CHUNK_INDEX).numericValue().intValue();
            String locationLabel = doc.get(FIELD_LOCATION_LABEL);
            String content = doc.get(FIELD_CONTENT);

            results.add(new SearchResult(
                    chunkId,
                    filePath,
                    rootPath,
                    buildSnippet(content),
                    chunkIndex,
                    scoreDoc.score,
                    mode,
                    locationLabel
            ));
        }
        return results;
    }

    private static String buildSnippet(String content) {
        if (content == null) {
            return "";
        }
        String collapsed = content.replaceAll("\\s+", " ").trim();
        if (collapsed.length() <= MAX_SNIPPET_LENGTH) {
            return collapsed;
        }
        return collapsed.substring(0, MAX_SNIPPET_LENGTH - 3).trim() + "...";
    }

    private static String normalizePath(Path path) {
        return path.toAbsolutePath().normalize().toString();
    }

    @Override
    public void close() throws IOException {
        IOException firstError = null;
        try {
            searcherManager.close();
        } catch (IOException e) {
            firstError = e;
        }
        try {
            indexWriter.close();
        } catch (IOException e) {
            if (firstError == null) {
                firstError = e;
            } else {
                firstError.addSuppressed(e);
            }
        }
        analyzer.close();
        try {
            directory.close();
        } catch (IOException e) {
            if (firstError == null) {
                firstError = e;
            } else {
                firstError.addSuppressed(e);
            }
        }
        if (firstError != null) {
            throw firstError;
        }
    }
}
