package com.zatikhoji.core.search;

import java.time.Instant;
import java.util.Objects;
import java.util.OptionalLong;

/**
 * Filter criteria applied during Lucene keyword, semantic, and hybrid searches.
 */
public record SearchFilter(
        Long modifiedAfterMillis,
        Long modifiedBeforeMillis
) {

    public static SearchFilter none() {
        return new SearchFilter(null, null);
    }

    public static SearchFilter fromDateFilter(DateFilter dateFilter) {
        return fromDateFilter(dateFilter, Instant.now());
    }

    public static SearchFilter fromDateFilter(DateFilter dateFilter, Instant now) {
        Objects.requireNonNull(dateFilter, "dateFilter must not be null");
        Objects.requireNonNull(now, "now must not be null");
        OptionalLong min = dateFilter.minLastModifiedMillis(now);
        return min.isPresent()
                ? new SearchFilter(min.getAsLong(), null)
                : none();
    }

    public boolean hasDateFilter() {
        return modifiedAfterMillis != null || modifiedBeforeMillis != null;
    }
}
