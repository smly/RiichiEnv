# Game Rules Configuration

Detailed game mechanics can be configured using the `GameRule` struct.

> [!NOTE]
> Configurable rule options are still under development and not yet exhaustive. If you find missing rules or have suggestions for additional configuration options, please report them via [GitHub Issues #43](https://github.com/smly/RiichiEnv/issues/43).

## Pao (Responsibility Payment)

When a winning hand includes a Pao-triggering Yakuman (Daisangen or Daisuushii), the Pao player shares payment responsibility with the deal-in player (Ron) or bears it alone (Tsumo).

For a **single Pao Yakuman** (e.g., Daisangen only), both platforms behave identically:

- **Ron**: The total is split 50/50 between the Pao player and the deal-in player.
- **Tsumo**: The Pao player pays the full amount. Other players pay nothing.

The `yakuman_pao_is_liability_only` flag only matters for **composite hands where Pao and non-Pao Yakumans coexist** (e.g., Daisangen + Tsuuiisou). In this case:

**Ron**: The flag controls the split between the Pao player and the deal-in player (both 4P and 3P):

- **Tenhou** (`false`): The **total** Ron amount is split 50/50 between the Pao player and the deal-in player.
- **Mahjong Soul** (`true`): Only the **Pao-triggering Yakuman portion** is split 50/50. The non-Pao Yakuman portion is paid entirely by the deal-in player.

**Tsumo**: The flag controls how the non-Pao Yakuman portion is settled (both 4P and 3P):

- **Tenhou** (`false`): Pao player pays the full Tsumo amount including non-Pao Yakumans. Other players pay nothing.
- **Mahjong Soul** (`true`): Pao player pays only the Pao-triggering Yakuman portion. The remaining Yakumans are split normally among all non-winning players.

| Flag | Description |
|------|-------------|
| `.yakuman_pao_is_liability_only` | Whether to limit Pao liability to the Pao-triggering Yakuman portion only when combined with non-Pao Yakumans (Mahjong Soul style). Affects both Ron and Tsumo settlement in both 4P and 3P. If false, Pao covers the full amount (Tenhou style). Does not affect single-Yakuman wins (both styles are identical). |

## Kuikae (Swap Calling) Restriction

Controls whether players are forbidden from discarding a tile that completes the same group they just called (including flank tiles for Chi). Both Tenhou and Mahjong Soul enforce this restriction.

| Flag | Description |
|------|-------------|
| `.kuikae_forbidden` | When `True`, kuikae is forbidden: after Chi/Pon, the called tile and flank tiles cannot be discarded. When `False`, no kuikae restriction applies. |

## Dealer's Initial Discard Metadata

`dealer_first_discard_is_tedashi` records any discard from the dealer's uninterrupted initial 14 tiles as tedashi (`tsumogiri=false`). It is enabled by `GameRule.default_mjsoul()` to match Mahjong Soul logs in both 3P and 4P. The Tenhou preset and custom constructor keep the previous behavior by default (`false`).

An initial kan or kita ends this convention; discarding its replacement tile can be tsumogiri. The initial drawn tile remains available for Tenhou (heavenly hand) scoring. Observations expose `forced_tedashi` so action encoders can follow the same convention without removing the drawn-tile information. Explicit tsumogiri flags in imported MJAI events are preserved.

## Kokushi Musou Rules

| Flag | Description |
|------|-------------|
| `.allows_ron_on_ankan_for_kokushi_musou` | Whether to allow Ron on a closed Kan (Ankan) for Kokushi Musou (Chankan). |

## Double Yakuman Pattern Rules

Controls whether specific Yakuman pattern variants are treated as Double Yakuman. Tenhou treats all pattern variants as single Yakuman, while Mahjong Soul treats them as Double Yakuman. Note that combinations of independent Yakuman (e.g., Tsuuiisou + Daisangen) always stack regardless of these flags.

| Flag | Description |
|------|-------------|
| `.is_kokushi_musou_13machi_double` | Whether to treat Kokushi Musou 13-sided wait (国士無双十三面待ち) as a Double Yakuman. |
| `.is_suuankou_tanki_double` | Whether to treat Suuankou Tanki (四暗刻単騎) as a Double Yakuman. |
| `.is_junsei_chuurenpoutou_double` | Whether to treat Junsei Chuurenpoutou (純正九蓮宝燈) as a Double Yakuman. |
| `.is_daisuushii_double` | Whether to treat Daisuushii (大四喜) as a Double Yakuman. |

## Sanchaho (Triple Ron)

| Flag | Description |
|------|-------------|
| `.sanchaho_is_draw` | Whether triple ron (三家和, all non-discarders declaring Ron simultaneously) causes an abortive draw. When enabled (Tenhou), no scoring occurs and the round ends as a draw with renchan. When disabled (Mahjong Soul), all three Ron declarations are processed normally. |

## Heavenly Hand (Tenhou) Winning Tile

The dealer's 14 starting tiles have no real winning tile, but some yakuman depend on one: Suuankou Tanki and Junsei Chuurenpoutou. By default the last dealt tile is the winning tile. Mahjong Soul instead scores the hand with whichever tile pays the most, so Tenhou + Suuankou is always Suuankou Tanki when the hand allows it. Tenhou + Kokushi Musou is always read as the 13-sided wait, whatever this flag says.

| Flag | Description |
|------|-------------|
| `.heavenly_hand_picks_best_win_tile` | Whether a heavenly hand is scored with the highest-paying of the dealer's 14 tiles as the winning tile (Mahjong Soul). If false, the last dealt tile is the winning tile. |

## Kan Dora Reveal Timing

The usual MJAI event order depends on the type of kan.

**Ankan (closed kan):**

Event order: `ankan` → `dora` → `tsumo`

The kan dora indicator is revealed immediately after the ankan declaration, before the rinshan tsumo draw. This means the new kan dora **applies** to a rinshan tsumo win.

**Daiminkan / Kakan (open kan):**

Event order: `daiminkan`/`kakan` → `tsumo` → `dora` → `dahai`

The rinshan draw occurs first, then the kan dora indicator is revealed before the next discard. This means the new kan dora does **not** apply to a rinshan tsumo win from an open kan.

If an open kan is followed by a kakan or kita before the next discard, the Tenhou preset keeps the previous indicator hidden during the ron decision. If everyone passes, the indicator becomes visible before the next replacement draw. The Mahjong Soul preset reveals it at the declaration.

In Tenhou sanma, a kita after four kans by multiple players can end the hand. If the fourth indicator is already visible when kita is declared, an unclaimed kita triggers a four-kan abortive draw. If the indicator is still pending, it is revealed and the player takes a replacement draw.

The Mahjong Soul preset proceeds to the replacement draw after an unclaimed kita in both cases.

## Platform-Specific Rule Presets

Differences in standard ranked match rules across major platforms.

| Flag | `default_tenhou()` | `default_mjsoul()` |
|------|--------|--------------|
| `.allows_ron_on_ankan_for_kokushi_musou` | `False` | `True` |
| `.is_kokushi_musou_13machi_double` | `False` | `True` |
| `.is_suuankou_tanki_double` | `False` | `True` |
| `.is_junsei_chuurenpoutou_double` | `False` | `True` |
| `.is_daisuushii_double` | `False` | `True` |
| `.yakuman_pao_is_liability_only` | `False` | `True` |
| `.sanchaho_is_draw` | `True` | `False` |
| `.heavenly_hand_picks_best_win_tile` | `False` | `True` |
| `.chankan_precedes_pending_kan_dora` | `True` | `False` |
| `.kita_ron_precedes_pending_kan_dora` | `True` | `False` |
| `.kita_after_fourth_kan_aborts` | `True` | `False` |

The same presets apply to both 4-player and 3-player (sanma) games. The number of players is determined automatically from the game mode or replay data.
