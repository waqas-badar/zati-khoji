package com.zatikhoji.core.search;

import java.time.Duration;
import java.time.Instant;
import java.util.OptionalLong;

/**
 * User-friendly modification-date filter presets for local file search.
 */
public enum DateFilter {
    ANY_TIME("Any time"),
    LAST_24_HOURS("Last 24 hours"),
    LAST_7_DAYS("Last 7 days"),
    LAST_30_DAYS("Last 30 days"),
    LAST_YEAR("Last year");

    private final String displayName;

    DateFilter(String displayName) {
        this.displayName = displayName;
    }

    public String displayName() {
        return displayName;
    }

    public OptionalLong minLastModifiedMillis(Instant now) {
        return switch (this) {
            case ANY_TIME -> OptionalLong.empty();
            case LAST_24_HOURS -> OptionalLong.of(now.minus(Duration.ofHours(24)).toEpochMilli());
            case LAST_7_DAYS -> OptionalLong.of(now.minus(Duration.ofDays(7)).toEpochMilli());
            case LAST_30_DAYS -> OptionalLong.of(now.minus(Duration.ofDays(30)).toEpochMilli());
            case LAST_YEAR -> OptionalLong.of(now.minus(Duration.ofDays(365)).toEpochMilli());
        };
    }

    @Override
    public String toString() {
        return displayName;
    }
}
