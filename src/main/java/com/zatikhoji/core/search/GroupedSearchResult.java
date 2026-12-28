package com.zatikhoji.core.search;

import java.nio.file.Path;
import java.util.List;
import java.util.Objects;

/**
 * File-wise grouped search result combining all matching chunks from the same file,
 * ordered by the relevance of its best matching passage.
 */
public record GroupedSearchResult(
        Path filePath,
        Path rootPath,
        SearchResult bestMatch,
        List<SearchResult> allMatches
) {

    public GroupedSearchResult {
        Objects.requireNonNull(filePath, "filePath must not be null");
        Objects.requireNonNull(rootPath, "rootPath must not be null");
        Objects.requireNonNull(bestMatch, "bestMatch must not be null");
        Objects.requireNonNull(allMatches, "allMatches must not be null");
        if (allMatches.isEmpty()) {
            throw new IllegalArgumentException("allMatches must not be empty");
        }
        allMatches = List.copyOf(allMatches);
    }

    public int matchCount() {
        return allMatches.size();
    }

    public float score() {
        return bestMatch.score();
    }
}
