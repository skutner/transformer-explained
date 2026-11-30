# Training texts: sources

The playground trains on these files. Both are public-domain literary texts. They are downloaded once and turned into plain text with `node tools/prepare-texts.mjs`.

| File | What it is | Source | Retrieved | Size | Status |
| --- | --- | --- | --- | --- | --- |
| `en-shakespeare.txt` | "Tiny Shakespeare": about 40,000 lines of dialogue from Shakespeare's plays, a widely used character-level training text | <https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt> (file in the `karpathy/char-rnn` repository) | 30 Nov 2026 | 1,115,394 bytes, unchanged from the source (sha256 `86c4e6aa…c565ed`) | Shakespeare's plays are in the public domain. |
| `ro-creanga.txt` | Ion Creangă, *Amintiri din copilărie* (1880–1881), parts I–IV | <https://ro.wikisource.org/wiki/Amintiri_din_copil%C4%83rie> (wikitext via `action=raw`) | 30 Nov 2026 | 154,233 bytes after conversion (source wikitext sha256 `b3324ea1…44ac0`) | Public domain: the author died in 1889. |

## Conversion of `ro-creanga.txt`

The converter is `wikitextToPlain` in `tools/prepare-texts.mjs`. It:
- removes the page templates, the two footnotes and the category links;
- keeps link labels and drops bold and italic quote marks;
- turns the part headings into lines "I.", "II.", "III." and "IV.";
- replaces the old cedilla letters ş and ţ with the correct comma-below ș and ț.

The text itself is otherwise unchanged.

The built-in generated texts (names, simple sentences, additions) are produced by the site's own code and need no source.
