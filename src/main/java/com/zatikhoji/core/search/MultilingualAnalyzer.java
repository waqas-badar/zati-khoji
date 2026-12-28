package com.zatikhoji.core.search;

import org.apache.lucene.analysis.Analyzer;
import org.apache.lucene.analysis.LowerCaseFilter;
import org.apache.lucene.analysis.TokenFilter;
import org.apache.lucene.analysis.TokenStream;
import org.apache.lucene.analysis.Tokenizer;
import org.apache.lucene.analysis.miscellaneous.ASCIIFoldingFilter;
import org.apache.lucene.analysis.standard.StandardTokenizer;
import org.apache.lucene.analysis.tokenattributes.CharTermAttribute;

import java.io.IOException;
import java.text.Normalizer;

/**
 * Lightweight multilingual Lucene {@link Analyzer} supporting Latin accents, Unicode NFKC,
 * diacritic/harakat stripping, and Arabic/Urdu/Persian script variant normalization
 * (e.g., {@code café -> cafe}, {@code ي -> ی}, {@code ك -> ک}, {@code أ/إ/آ -> ا}).
 */
public final class MultilingualAnalyzer extends Analyzer {

    @Override
    protected TokenStreamComponents createComponents(String fieldName) {
        Tokenizer tokenizer = new StandardTokenizer();
        TokenStream stream = new LowerCaseFilter(tokenizer);
        stream = new ASCIIFoldingFilter(stream);
        stream = new UnicodeNormalizationFilter(stream);
        return new TokenStreamComponents(tokenizer, stream);
    }

    private static final class UnicodeNormalizationFilter extends TokenFilter {

        private final CharTermAttribute termAttr = addAttribute(CharTermAttribute.class);

        UnicodeNormalizationFilter(TokenStream input) {
            super(input);
        }

        @Override
        public boolean incrementToken() throws IOException {
            if (!input.incrementToken()) {
                return false;
            }
            String normalized = normalizeToken(termAttr.toString());
            termAttr.setEmpty().append(normalized);
            return true;
        }

        static String normalizeToken(String raw) {
            String nfkc = Normalizer.normalize(raw, Normalizer.Form.NFKC);
            StringBuilder sb = new StringBuilder(nfkc.length());
            for (int i = 0; i < nfkc.length(); i++) {
                char c = nfkc.charAt(i);
                int type = Character.getType(c);
                // Strip non-spacing combining marks (Arabic/Urdu harakat, accent marks) and tatweel
                if (type == Character.NON_SPACING_MARK || c == '\u0640') {
                    continue;
                }
                sb.append(foldScriptVariant(c));
            }
            return sb.toString();
        }

        private static char foldScriptVariant(char c) {
            return switch (c) {
                // Alef variants -> plain Alef
                case '\u0622', '\u0623', '\u0625', '\u0671' -> '\u0627';
                // Arabic Yeh / Alef Maksura -> Farsi/Urdu Yeh
                case '\u064A', '\u0649' -> '\u06CC';
                // Arabic Kaf -> Farsi/Urdu Keheh
                case '\u0643' -> '\u06A9';
                // Teh Marbuta -> Heh
                case '\u0629', '\u06C0' -> '\u0647';
                default -> c;
            };
        }
    }
}
