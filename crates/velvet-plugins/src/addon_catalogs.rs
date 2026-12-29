//! Stremio `catalog` resource support: opaque discovery feed ids, catalog
//! HTTP fetches under the same SSRF / size / redirect caps as streams, and
//! bounded mapping of Meta Preview objects into Velvet [`MediaItem`]s.
//!
//! Feed ids are `addoncat:<addon_id>:<type>:<catalog_id>` — never an addon
//! URL. Only catalogs advertised by a currently configured addon's cached
//! manifest are served.

use std::sync::Arc;
use std::time::Duration;

use serde::Deserialize;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use velvet_proto::{
    AdaptivePalette, AddonCatalogChoice, DiscoveryCategory, ExternalIds, MediaItem, MediaKind,
};

use crate::addon_caps::{CatalogDescriptor, ManifestCaps, valid_catalog_id, valid_catalog_token};
use crate::addons::{
    AddonError, LenientStr, StremioAddon, drain_map, drain_seq, get_body, lenient_visitor,
    sanitize_label, valid_addon_id, valid_imdb_id,
};
use crate::transport::HttpTransport;

/// Prefixed feed ids for Stremio addon catalogs in `/api/v1/discovery`.
pub const ADDON_CATALOG_FEED_PREFIX: &str = "addoncat:";
/// Catalog JSON responses are typically small; keep the same hard cap as
/// stream scrapes so a hostile body cannot grow past the transport limit.
pub(crate) const MAX_CATALOG_BYTES: usize = crate::transport::MAX_RESPONSE_BYTES;
/// Metas kept per catalog page (same ceiling as guest catalog lists).
const MAX_METAS: usize = crate::MAX_GUEST_LIST_ITEMS;
/// Longest feed id served. TV engines keep the requested feed key in a 96-byte
/// buffer, so a longer id would come back cut off and unknown.
const MAX_FEED_ID_BYTES: usize = 96;

/// What a feed id resolves to: how its shelf is listed and where it reads from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AddonCatalogFeed {
    pub title: String,
    /// Velvet discovery section: `movies`, `tv`, or `anime`.
    pub section: String,
    /// Opaque tag of the addon URL, so cached pages of another URL never match.
    pub source: String,
}

/// One resolved catalog shelf: the addon that serves it and the descriptor
/// from that addon's manifest.
#[derive(Debug, Clone)]
pub struct ResolvedAddonCatalog {
    pub addon: Arc<StremioAddon>,
    pub catalog: CatalogDescriptor,
}

/// True when `feed` uses the addon-catalog feed namespace.
pub fn is_addon_catalog_feed(feed: &str) -> bool {
    feed.starts_with(ADDON_CATALOG_FEED_PREFIX)
}

/// Parse `addoncat:<addon_id>:<type>:<catalog_id>` into its parts.
///
/// `catalog_id` may itself contain `:` (Stremio allows any unique string), so
/// everything after the third segment is the catalog id.
pub fn parse_addon_catalog_feed(feed: &str) -> Option<(&str, &str, &str)> {
    if feed.len() > MAX_FEED_ID_BYTES {
        return None;
    }
    let rest = feed.strip_prefix(ADDON_CATALOG_FEED_PREFIX)?;
    let (addon_id, rest) = rest.split_once(':')?;
    let (type_, catalog_id) = rest.split_once(':')?;
    if !valid_addon_id(addon_id) || !valid_catalog_token(type_) || !valid_catalog_id(catalog_id) {
        return None;
    }
    Some((addon_id, type_, catalog_id))
}

/// Build an opaque feed id for one catalog of a configured addon. `None` when
/// a part is not a valid token or the id is too long for TV engines.
pub fn addon_catalog_feed_id(addon_id: &str, type_: &str, catalog_id: &str) -> Option<String> {
    if !valid_addon_id(addon_id) || !valid_catalog_token(type_) || !valid_catalog_id(catalog_id) {
        return None;
    }
    let feed = format!("{ADDON_CATALOG_FEED_PREFIX}{addon_id}:{type_}:{catalog_id}");
    (feed.len() <= MAX_FEED_ID_BYTES).then_some(feed)
}

/// Map a Stremio catalog `type` onto a Velvet discovery section.
pub fn section_for_catalog_type(type_: &str) -> Option<&'static str> {
    match type_ {
        "movie" => Some("movies"),
        "series" | "tv" => Some("tv"),
        "anime" => Some("anime"),
        _ => None,
    }
}

/// The stored key of one catalog shelf: `<type>:<catalog_id>`.
pub fn catalog_key(type_: &str, catalog_id: &str) -> String {
    format!("{type_}:{catalog_id}")
}

/// True when the addon serves neither streams nor subtitles.
pub fn catalog_only(caps: &ManifestCaps) -> bool {
    caps.stream.is_none() && caps.subtitles.is_none() && caps.offers_catalog
}

/// Whether a shelf is shown under Lists.
///
/// An explicit selection (from `secrets.toml` or the setup API) wins. Without
/// one, catalog-only addons show every shelf and addons that also serve
/// streams or subtitles show none, so existing stream setups stay unchanged
/// until the user opts in.
pub fn catalog_enabled(
    selection: Option<&[String]>,
    caps: &ManifestCaps,
    catalog: &CatalogDescriptor,
) -> bool {
    match selection {
        Some(keys) => {
            let key = catalog_key(&catalog.type_, &catalog.id);
            keys.contains(&key)
        }
        None => catalog_only(caps),
    }
}

/// True when `key` is a well-formed `<type>:<catalog_id>` selection key.
pub fn valid_catalog_key(key: &str) -> bool {
    key.split_once(':').is_some_and(|(type_, id)| {
        valid_catalog_token(type_)
            && section_for_catalog_type(type_).is_some()
            && valid_catalog_id(id)
    })
}

/// Discovery categories for the catalogs `addon` has enabled, from `caps`.
pub fn discovery_categories_for(
    addon: &StremioAddon,
    caps: &ManifestCaps,
) -> Vec<DiscoveryCategory> {
    let selection = addon.catalogs.as_deref();
    let enabled: Vec<_> = servable_catalogs(addon, caps)
        .filter(|(c, ..)| catalog_enabled(selection, caps, c))
        .collect();
    let multi = enabled.len() > 1;
    enabled
        .into_iter()
        .map(|(c, section, id)| DiscoveryCategory {
            id,
            label: catalog_label(&addon.name, &c.name, multi),
            group: "list".into(),
            section: section.into(),
        })
        .collect()
}

/// Every catalog of `addon` that setup can offer, with its current choice.
pub fn catalog_choices_for(addon: &StremioAddon, caps: &ManifestCaps) -> Vec<AddonCatalogChoice> {
    let selection = addon.catalogs.as_deref();
    servable_catalogs(addon, caps)
        .map(|(c, section, _)| AddonCatalogChoice {
            key: catalog_key(&c.type_, &c.id),
            name: c.name.clone(),
            section: section.into(),
            enabled: catalog_enabled(selection, caps, c),
        })
        .collect()
}

/// The advertised catalogs Velvet can serve, with their section and feed id.
fn servable_catalogs<'a>(
    addon: &'a StremioAddon,
    caps: &'a ManifestCaps,
) -> impl Iterator<Item = (&'a CatalogDescriptor, &'static str, String)> {
    caps.catalogs.iter().filter_map(|c| {
        let section = section_for_catalog_type(&c.type_)?;
        let id = addon_catalog_feed_id(&addon.id, &c.type_, &c.id)?;
        Some((c, section, id))
    })
}

fn catalog_label(addon_name: &str, catalog_name: &str, multi: bool) -> String {
    let catalog = sanitize_label(catalog_name)
        .or_else(|| sanitize_label(addon_name))
        .unwrap_or_else(|| "Catalog".into());
    if multi {
        let addon = sanitize_label(addon_name).unwrap_or_else(|| "Addon".into());
        if addon != catalog {
            return format!("{addon}: {catalog}");
        }
    }
    catalog
}

/// One fetched catalog page.
#[derive(Debug, Default)]
pub struct CatalogPage {
    pub items: Vec<MediaItem>,
    pub has_more: bool,
    /// Metas the addon returned, before mapping drops unusable ones. This is
    /// the addon's page size, which later pages use as their `skip` step.
    pub raw_count: u32,
}

/// Card id prefix of a Kitsu-only catalog entry.
pub const KITSU_ONLY_PREFIX: &str = "anime:kitsu-";

async fn fetch_raw_page(
    transport: &dyn HttpTransport,
    addon: &StremioAddon,
    catalog: &CatalogDescriptor,
    skip: Option<u32>,
) -> Result<(Vec<MediaItem>, u32), AddonError> {
    let url = addon.url.catalog_url(&catalog.type_, &catalog.id, skip);
    let body = get_body(
        transport,
        url,
        addon.scope,
        addon.timeout.max(Duration::from_secs(6)),
        MAX_CATALOG_BYTES,
    )
    .await?;
    let decoded = decode_catalog(&body)?;
    drop(body);
    let raw_count = u32::try_from(decoded.metas.len()).unwrap_or(u32::MAX);
    let kind = media_kind_for_type(&catalog.type_).unwrap_or(MediaKind::Movie);
    let items = decoded
        .metas
        .into_iter()
        .filter_map(|meta| meta_to_media_item(meta, kind))
        .collect();
    Ok((items, raw_count))
}

/// Fetch one page of a Stremio catalog and map metas into [`MediaItem`]s.
///
/// Stremio addons choose their own page size (often 20 to 50, not 100), so
/// page N > 1 asks for `skip = (N - 1) * step`, where `step` is how many metas
/// page 1 returned. A page that comes back as full as page 1 may have more.
pub async fn fetch_catalog_page(
    transport: &dyn HttpTransport,
    addon: &StremioAddon,
    catalog: &CatalogDescriptor,
    page: u32,
) -> Result<CatalogPage, AddonError> {
    let page = page.max(1);
    if !catalog.supports_skip {
        if page > 1 {
            return Ok(CatalogPage::default());
        }
        let (items, raw_count) = fetch_raw_page(transport, addon, catalog, None).await?;
        return Ok(CatalogPage {
            items,
            has_more: false,
            raw_count,
        });
    }
    let (first, step) = fetch_raw_page(transport, addon, catalog, None).await?;
    if page == 1 {
        return Ok(CatalogPage {
            items: first,
            has_more: step > 0,
            raw_count: step,
        });
    }
    if step == 0 {
        return Ok(CatalogPage::default());
    }
    let skip = (page - 1).saturating_mul(step);
    let (items, raw_count) = fetch_raw_page(transport, addon, catalog, Some(skip)).await?;
    // An addon that ignores `skip` answers with page 1 again; stop there.
    let repeated = raw_count == step && items.iter().map(|i| &i.id).eq(first.iter().map(|i| &i.id));
    Ok(CatalogPage {
        has_more: raw_count >= step && raw_count > 0 && !repeated,
        items,
        raw_count,
    })
}

fn media_kind_for_type(type_: &str) -> Option<MediaKind> {
    match type_ {
        "movie" => Some(MediaKind::Movie),
        "series" | "tv" => Some(MediaKind::Series),
        "anime" => Some(MediaKind::Anime),
        _ => None,
    }
}

#[derive(Debug, Default)]
struct WireCatalogResponse {
    metas: Vec<WireMeta>,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct WireMeta {
    id: Option<String>,
    type_: Option<String>,
    name: Option<String>,
    poster: Option<String>,
    background: Option<String>,
    logo: Option<String>,
    description: Option<String>,
    release_info: Option<String>,
    imdb_rating: Option<String>,
    genres: Vec<String>,
    runtime: Option<String>,
}

fn decode_catalog(body: &[u8]) -> Result<WireCatalogResponse, AddonError> {
    serde_json::from_slice(body).map_err(|_| AddonError::InvalidResponse)
}

impl<'de> Deserialize<'de> for WireCatalogResponse {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = WireCatalogResponse;
            lenient_visitor!(WireCatalogResponse);
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(WireCatalogResponse::default())
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(WireCatalogResponse::default())
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(WireCatalogResponse::default())
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(WireCatalogResponse::default())
            }
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                drain_seq(seq).map(|_| WireCatalogResponse::default())
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = WireCatalogResponse::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "metas" => out.metas = map.next_value::<WireMetas>()?.0,
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_any(V)
    }
}

struct WireMetas(Vec<WireMeta>);

impl<'de> Deserialize<'de> for WireMetas {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vec<WireMeta>;
            lenient_visitor!(Vec<WireMeta>);
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                drain_map(map).map(|_| Vec::new())
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(MaybeMeta(meta)) = seq.next_element()? {
                    if let Some(meta) = meta
                        && out.len() < MAX_METAS
                    {
                        out.push(meta);
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_any(V).map(WireMetas)
    }
}

struct MaybeMeta(Option<WireMeta>);

impl<'de> Deserialize<'de> for MaybeMeta {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Option<WireMeta>;
            lenient_visitor!(Option<WireMeta>);
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(None)
            }
            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<Self::Value, A::Error> {
                drain_seq(seq).map(|_| None)
            }
            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut meta = WireMeta::default();
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "id" => meta.id = map.next_value::<LenientStr>()?.0,
                        "type" => meta.type_ = map.next_value::<LenientStr>()?.0,
                        "name" => meta.name = map.next_value::<LenientStr>()?.0,
                        "poster" => meta.poster = map.next_value::<LenientStr>()?.0,
                        "background" => meta.background = map.next_value::<LenientStr>()?.0,
                        "logo" => meta.logo = map.next_value::<LenientStr>()?.0,
                        "description" => meta.description = map.next_value::<LenientStr>()?.0,
                        "releaseInfo" => meta.release_info = map.next_value::<LenientStr>()?.0,
                        "imdbRating" => meta.imdb_rating = map.next_value::<LenientStr>()?.0,
                        "runtime" => meta.runtime = map.next_value::<LenientStr>()?.0,
                        "genres" => meta.genres = map.next_value::<WireGenreList>()?.0,
                        _ => {
                            map.next_value::<IgnoredAny>()?;
                        }
                    }
                }
                Ok(Some(meta))
            }
        }
        d.deserialize_any(V).map(MaybeMeta)
    }
}

struct WireGenreList(Vec<String>);

impl<'de> Deserialize<'de> for WireGenreList {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> Visitor<'de> for V {
            type Value = Vec<String>;
            lenient_visitor!(Vec<String>);
            fn visit_u64<E: de::Error>(self, _: u64) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_i64<E: de::Error>(self, _: i64) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_f64<E: de::Error>(self, _: f64) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_str<E: de::Error>(self, _: &str) -> Result<Self::Value, E> {
                Ok(Vec::new())
            }
            fn visit_map<A: MapAccess<'de>>(self, map: A) -> Result<Self::Value, A::Error> {
                drain_map(map).map(|_| Vec::new())
            }
            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<Self::Value, A::Error> {
                let mut out = Vec::new();
                while let Some(LenientStr(value)) = seq.next_element()? {
                    if let Some(g) = value.filter(|s| !s.is_empty())
                        && out.len() < 32
                    {
                        out.push(g.chars().take(64).collect());
                    }
                }
                Ok(out)
            }
        }
        d.deserialize_any(V).map(WireGenreList)
    }
}

/// Map one Stremio meta into a Velvet card, or `None` when it has no usable id.
pub(crate) fn meta_to_media_item(meta: WireMeta, fallback_kind: MediaKind) -> Option<MediaItem> {
    let raw_id = meta.id.as_deref()?.trim();
    if raw_id.is_empty() {
        return None;
    }
    let kind = meta
        .type_
        .as_deref()
        .and_then(media_kind_for_type)
        .unwrap_or(fallback_kind);
    let (ids, media_id) = normalize_meta_ids(raw_id, kind)?;
    let title = meta
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.chars().take(256).collect())
        .unwrap_or_else(|| media_id.clone());
    let year = meta.release_info.as_deref().and_then(parse_release_year);
    let overview = meta
        .description
        .unwrap_or_default()
        .chars()
        .take(4_096)
        .collect();
    let rating = meta
        .imdb_rating
        .as_deref()
        .and_then(|s| s.parse::<f32>().ok());
    let runtime_mins = meta.runtime.as_deref().and_then(parse_runtime_mins);
    let poster = cap_http_url(meta.poster);
    let backdrop = cap_http_url(meta.background);
    let clearlogo = cap_http_url(meta.logo);
    Some(MediaItem {
        id: media_id,
        ids,
        kind,
        title,
        year,
        premiered: None,
        overview,
        rating,
        rating_source: None,
        mdblist_score: None,
        runtime_mins,
        certification: None,
        director: None,
        genres: meta.genres,
        poster_path: poster,
        landscape_path: backdrop.clone(),
        backdrop_path: backdrop,
        clearlogo_path: clearlogo,
        trailer_youtube_key: None,
        original_language: None,
        palette: AdaptivePalette::default(),
        progress: None,
        up_next: None,
        work_id: None,
        airing: None,
        poster_has_title: true,
        backdrop_is_composed: false,
        connections: Vec::new(),
        run: None,
        print_ready: None,
        saved: false,
        watched: false,
    })
}

/// Prefer TMDb / IMDb / Kitsu ids so detail & scrape follow Velvet's normal
/// identity paths. Unknown shapes are dropped rather than inventing ids.
fn normalize_meta_ids(raw_id: &str, kind: MediaKind) -> Option<(ExternalIds, String)> {
    let prefix = kind.as_str();
    if valid_imdb_id(raw_id) {
        return Some((
            ExternalIds {
                tmdb: None,
                imdb: Some(raw_id.to_string()),
                trakt: None,
            },
            format!("{prefix}:{raw_id}"),
        ));
    }
    if let Some(tmdb) = raw_id.strip_prefix("tmdb:").and_then(parse_positive_id) {
        return Some((
            ExternalIds {
                tmdb: Some(tmdb),
                imdb: None,
                trakt: None,
            },
            format!("{prefix}:{tmdb}"),
        ));
    }
    if let Some(kitsu) = raw_id.strip_prefix("kitsu:").and_then(parse_positive_id) {
        // The Brain swaps this id for the native `work:<id>` card, or drops
        // the entry when the identity graph does not know it.
        return Some((
            ExternalIds {
                tmdb: None,
                imdb: None,
                trakt: None,
            },
            format!("{KITSU_ONLY_PREFIX}{kitsu}"),
        ));
    }
    None
}

fn parse_positive_id(raw: &str) -> Option<u64> {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    raw.parse::<u64>().ok().filter(|&id| id > 0)
}

fn parse_release_year(info: &str) -> Option<u16> {
    let digits: String = info.chars().take_while(|c| c.is_ascii_digit()).collect();
    if digits.len() == 4 {
        digits
            .parse::<u16>()
            .ok()
            .filter(|y| (1870..=2100).contains(y))
    } else {
        None
    }
}

fn parse_runtime_mins(runtime: &str) -> Option<u16> {
    let digits: String = runtime
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u16>().ok().filter(|&m| m > 0 && m < 24 * 60)
}

fn cap_http_url(raw: Option<String>) -> Option<String> {
    let url = raw?.trim().to_string();
    if url.is_empty() || url.len() > crate::MAX_GUEST_STRING_BYTES {
        return None;
    }
    let parsed = url::Url::parse(&url).ok()?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return None;
    }
    Some(url)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::addons::{NetworkScope, normalize_addon_url};
    use crate::transport::{OutboundRequest, OutboundResponse};
    use futures::future::BoxFuture;
    use std::collections::HashMap;
    use std::sync::Mutex;

    #[test]
    fn feed_ids_round_trip_and_reject_urls() {
        let id = addon_catalog_feed_id("indiastreams", "movie", "trending").unwrap();
        assert_eq!(id, "addoncat:indiastreams:movie:trending");
        assert_eq!(
            parse_addon_catalog_feed(&id),
            Some(("indiastreams", "movie", "trending"))
        );
        assert!(addon_catalog_feed_id("x", "movie", "https://evil").is_none());
        // MDBList-style ids contain ':'.
        let mdblist = addon_catalog_feed_id("mdb", "movie", "mdblist:12345").unwrap();
        assert_eq!(mdblist, "addoncat:mdb:movie:mdblist:12345");
        assert_eq!(
            parse_addon_catalog_feed(&mdblist),
            Some(("mdb", "movie", "mdblist:12345"))
        );
        assert!(valid_catalog_key("movie:mdblist:12345"));
        assert!(!valid_catalog_key("channel:live"));
        assert!(parse_addon_catalog_feed("addoncat:x:movie:a/b").is_none());
        assert!(parse_addon_catalog_feed("trending_movies").is_none());
    }

    #[test]
    fn feed_ids_fit_the_tv_engine_key_buffer() {
        let addon = "a".repeat(20);
        // `addoncat:` + 20 + `:movie:` leaves 60 bytes for the catalog id.
        let longest = addon_catalog_feed_id(&addon, "movie", &"c".repeat(60)).unwrap();
        assert_eq!(longest.len(), 96);
        assert!(parse_addon_catalog_feed(&longest).is_some());
        assert!(addon_catalog_feed_id(&addon, "movie", &"c".repeat(61)).is_none());
        assert!(parse_addon_catalog_feed(&format!("{longest}c")).is_none());
    }

    #[test]
    fn dot_segments_are_not_catalog_tokens() {
        for dots in [".", ".."] {
            assert!(addon_catalog_feed_id("demo", "movie", dots).is_none());
            assert!(addon_catalog_feed_id("demo", dots, "top").is_none());
            assert!(parse_addon_catalog_feed(&format!("addoncat:demo:movie:{dots}")).is_none());
            assert!(parse_addon_catalog_feed(&format!("addoncat:demo:{dots}:top")).is_none());
            assert!(!valid_catalog_key(&format!("movie:{dots}")));
        }
        assert!(addon_catalog_feed_id("demo", "movie", "top.2024").is_some());
    }

    #[test]
    fn meta_ids_normalize_imdb_tmdb_and_kitsu() {
        let imdb = meta_to_media_item(
            WireMeta {
                id: Some("tt0111161".into()),
                name: Some("The Shawshank Redemption".into()),
                release_info: Some("1994".into()),
                poster: Some("https://cdn.example/p.jpg".into()),
                description: Some("Hope".into()),
                ..Default::default()
            },
            MediaKind::Movie,
        )
        .unwrap();
        assert_eq!(imdb.id, "movie:tt0111161");
        assert_eq!(imdb.ids.imdb.as_deref(), Some("tt0111161"));
        assert_eq!(imdb.year, Some(1994));

        let tmdb = meta_to_media_item(
            WireMeta {
                id: Some("tmdb:603".into()),
                type_: Some("movie".into()),
                name: Some("The Matrix".into()),
                ..Default::default()
            },
            MediaKind::Series,
        )
        .unwrap();
        assert_eq!(tmdb.id, "movie:603");
        assert_eq!(tmdb.ids.tmdb, Some(603));
        assert_eq!(tmdb.kind, MediaKind::Movie);

        let kitsu = meta_to_media_item(
            WireMeta {
                id: Some("kitsu:7442".into()),
                type_: Some("anime".into()),
                name: Some("Attack on Titan".into()),
                ..Default::default()
            },
            MediaKind::Anime,
        )
        .unwrap();
        assert_eq!(kitsu.id, "anime:kitsu-7442");
        assert!(
            meta_to_media_item(
                WireMeta {
                    id: Some("junk".into()),
                    ..Default::default()
                },
                MediaKind::Movie
            )
            .is_none()
        );
    }

    #[test]
    fn discovery_categories_use_list_group_and_skip_unknown_types() {
        let addon = Arc::new(StremioAddon {
            id: "cinemeta".into(),
            name: "Cinemeta".into(),
            url: normalize_addon_url("https://v3-cinemeta.strem.io", NetworkScope::Public).unwrap(),
            scope: NetworkScope::Public,
            timeout: Duration::from_secs(5),
            from_env: false,
            allow_p2p_engine: false,
            catalogs: None,
            incarnation: 1,
        });
        let caps = ManifestCaps {
            stream: None,
            subtitles: None,
            offers_catalog: true,
            catalogs: vec![
                CatalogDescriptor {
                    type_: "movie".into(),
                    id: "top".into(),
                    name: "Top Movies".into(),
                    supports_skip: true,
                },
                CatalogDescriptor {
                    type_: "channel".into(),
                    id: "live".into(),
                    name: "Live".into(),
                    supports_skip: false,
                },
                CatalogDescriptor {
                    type_: "series".into(),
                    id: "top".into(),
                    name: "Top Series".into(),
                    supports_skip: true,
                },
                CatalogDescriptor {
                    type_: "movie".into(),
                    id: "c".repeat(MAX_FEED_ID_BYTES),
                    name: "Too Long".into(),
                    supports_skip: true,
                },
            ],
        };
        let cats = discovery_categories_for(&addon, &caps);
        assert_eq!(cats.len(), 2);
        assert!(cats.iter().all(|c| c.group == "list"));
        assert_eq!(cats[0].section, "movies");
        assert_eq!(cats[1].section, "tv");
        assert!(cats[0].label.contains("Top Movies"));
        assert!(!format!("{cats:?}").contains("strem.io"));
        let offered: Vec<_> = catalog_choices_for(&addon, &caps)
            .into_iter()
            .map(|choice| choice.key)
            .collect();
        assert_eq!(offered, ["movie:top", "series:top"]);
    }

    struct Script {
        replies: HashMap<String, (u16, String)>,
        seen: Arc<Mutex<Vec<String>>>,
    }

    impl HttpTransport for Script {
        fn send(
            &self,
            req: OutboundRequest,
        ) -> BoxFuture<'static, Result<OutboundResponse, String>> {
            let path = req.url.path().to_string();
            self.seen.lock().unwrap().push(path.clone());
            let (status, body) = self
                .replies
                .get(&path)
                .cloned()
                .unwrap_or((404, "{}".into()));
            Box::pin(async move {
                Ok(OutboundResponse {
                    status,
                    headers: Vec::new(),
                    body: body.into_bytes(),
                })
            })
        }
    }

    #[tokio::test]
    async fn catalog_fetch_paginates_with_skip_and_maps_metas() {
        let url =
            normalize_addon_url("https://catalog.example.com/cfg", NetworkScope::Public).unwrap();
        let addon = StremioAddon {
            id: "demo".into(),
            name: "Demo".into(),
            url: url.clone(),
            scope: NetworkScope::Public,
            timeout: Duration::from_secs(5),
            from_env: false,
            allow_p2p_engine: false,
            catalogs: None,
            incarnation: 1,
        };
        let seen = Arc::new(Mutex::new(Vec::new()));
        let mut replies = HashMap::new();
        replies.insert(
            "/cfg/catalog/movie/top.json".into(),
            (
                200,
                r#"{"metas":[{"id":"tt0111161","type":"movie","name":"Shawshank","releaseInfo":"1994","poster":"https://cdn.example/a.jpg"}]}"#
                    .into(),
            ),
        );
        replies.insert(
            "/cfg/catalog/movie/top/skip=1.json".into(),
            (
                200,
                r#"{"metas":[{"id":"tmdb:603","type":"movie","name":"Matrix"}]}"#.into(),
            ),
        );
        let transport = Script {
            replies,
            seen: seen.clone(),
        };
        let catalog = CatalogDescriptor {
            type_: "movie".into(),
            id: "top".into(),
            name: "Top".into(),
            supports_skip: true,
        };
        let page1 = fetch_catalog_page(&transport, &addon, &catalog, 1)
            .await
            .unwrap();
        assert_eq!(page1.items.len(), 1);
        assert!(
            page1.has_more,
            "a non-empty page may be followed by another"
        );
        assert_eq!(page1.items[0].ids.imdb.as_deref(), Some("tt0111161"));

        // Page 1 returned one meta, so page 2 asks for skip=1, not skip=100.
        let page2 = fetch_catalog_page(&transport, &addon, &catalog, 2)
            .await
            .unwrap();
        assert_eq!(page2.items[0].id, "movie:603");
        let paths = seen.lock().unwrap().clone();
        assert!(paths.iter().any(|p| p.ends_with("/catalog/movie/top.json")));
        assert!(
            paths
                .iter()
                .any(|p| p.ends_with("/catalog/movie/top/skip=1.json"))
        );
        assert!(!format!("{page1:?}{page2:?}").contains("catalog.example.com/cfg"));
    }

    #[tokio::test]
    async fn plugin_host_exposes_catalog_shelves_and_never_leaks_urls() {
        use crate::{AddonSecret, PluginHost, SecretConfig};

        #[derive(Clone)]
        struct CatalogMock {
            seen: Arc<Mutex<Vec<String>>>,
        }

        impl HttpTransport for CatalogMock {
            fn send(
                &self,
                req: OutboundRequest,
            ) -> BoxFuture<'static, Result<OutboundResponse, String>> {
                let path = req.url.path().to_string();
                self.seen.lock().unwrap().push(path.clone());
                let body = if path.ends_with("/manifest.json") {
                    r#"{"id":"demo","name":"IndiaStreams","resources":["catalog"],"catalogs":[{"type":"movie","id":"trending","name":"Trending in India","extra":[{"name":"skip"}]},{"type":"series","id":"hot","name":"Hot Shows","extraSupported":["skip"]}]}"#
                } else if path.ends_with("/catalog/movie/trending.json") {
                    r#"{"metas":[{"id":"tt0111161","type":"movie","name":"Shawshank","poster":"https://cdn.example/p.jpg","releaseInfo":"1994"}]}"#
                } else {
                    r#"{"metas":[]}"#
                };
                let body = body.to_string();
                Box::pin(async move {
                    Ok(OutboundResponse {
                        status: 200,
                        headers: Vec::new(),
                        body: body.into_bytes(),
                    })
                })
            }
        }

        let dir = std::env::temp_dir().join(format!(
            "velvet-addon-catalog-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let secrets = SecretConfig {
            addons: [(
                "indiastreams".into(),
                AddonSecret {
                    url: "https://catalog.example.com/SECRET_PATH_abc/manifest.json".into(),
                    name: Some("IndiaStreams".into()),
                    ..Default::default()
                },
            )]
            .into_iter()
            .collect(),
            ..Default::default()
        };
        let mock = CatalogMock {
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let host = PluginHost::load_from_dir_with_transport(&dir, secrets, Arc::new(mock.clone()))
            .await
            .unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        // Discovery reads cached manifests only; a cold addon is warmed in the
        // background and shows up on a later call.
        assert!(host.addon_catalog_categories().await.is_empty());
        let mut cats = Vec::new();
        for _ in 0..100 {
            cats = host.addon_catalog_categories().await;
            if !cats.is_empty() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert_eq!(cats.len(), 2);
        assert!(cats.iter().all(|c| c.group == "list"));
        assert_eq!(cats[0].id, "addoncat:indiastreams:movie:trending");
        assert_eq!(cats[0].section, "movies");
        assert_eq!(cats[1].section, "tv");
        let cats_json = serde_json::to_string(&cats).unwrap();
        assert!(!cats_json.contains("SECRET_PATH"));
        assert!(!cats_json.contains("catalog.example.com/SECRET"));

        let feed = &cats[0].id;
        let items = host.fetch_addon_catalog_feed(feed, 1).await.unwrap().items;
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].id, "movie:tt0111161");
        assert_eq!(items[0].ids.imdb.as_deref(), Some("tt0111161"));
        let items_json = serde_json::to_string(&items).unwrap();
        assert!(!items_json.contains("SECRET_PATH"));

        for unknown in ["addoncat:missing:movie:top", "trending_movies"] {
            assert!(host.fetch_addon_catalog_feed(unknown, 1).await.is_none());
        }
    }

    #[tokio::test]
    async fn short_first_page_still_paginates_by_its_own_size() {
        let url =
            normalize_addon_url("https://catalog.example.com/cfg", NetworkScope::Public).unwrap();
        let addon = StremioAddon {
            id: "demo".into(),
            name: "Demo".into(),
            url,
            scope: NetworkScope::Public,
            timeout: Duration::from_secs(5),
            from_env: false,
            allow_p2p_engine: false,
            catalogs: None,
            incarnation: 1,
        };
        let metas = |range: std::ops::Range<u32>| {
            let items: Vec<String> = range
                .map(|n| format!(r#"{{"id":"tt{n:07}","type":"movie","name":"M{n}"}}"#))
                .collect();
            format!(r#"{{"metas":[{}]}}"#, items.join(","))
        };
        let mut replies = HashMap::new();
        replies.insert("/cfg/catalog/movie/list.json".into(), (200, metas(1..41)));
        replies.insert(
            "/cfg/catalog/movie/list/skip=40.json".into(),
            (200, metas(41..61)),
        );
        let seen = Arc::new(Mutex::new(Vec::new()));
        let transport = Script {
            replies,
            seen: seen.clone(),
        };
        let catalog = CatalogDescriptor {
            type_: "movie".into(),
            id: "list".into(),
            name: "List".into(),
            supports_skip: true,
        };
        let page1 = fetch_catalog_page(&transport, &addon, &catalog, 1)
            .await
            .unwrap();
        assert_eq!(page1.items.len(), 40);
        assert!(page1.has_more, "a 40 item page is not necessarily the last");
        let page2 = fetch_catalog_page(&transport, &addon, &catalog, 2)
            .await
            .unwrap();
        assert_eq!(page2.items.len(), 20);
        assert_eq!(page2.items[0].ids.imdb.as_deref(), Some("tt0000041"));
        assert!(!page2.has_more, "a shorter page ends the catalog");
        assert!(
            seen.lock()
                .unwrap()
                .iter()
                .any(|p| p.ends_with("/skip=40.json"))
        );
    }

    #[test]
    fn catalog_selection_defaults_depend_on_addon_kind() {
        let movie = |id: &str| CatalogDescriptor {
            type_: "movie".into(),
            id: id.into(),
            name: id.into(),
            supports_skip: false,
        };
        let catalog_only = ManifestCaps {
            stream: None,
            subtitles: None,
            offers_catalog: true,
            catalogs: vec![movie("top")],
        };
        let combined = ManifestCaps {
            stream: Some(crate::addon_caps::ResourceCaps { rules: Vec::new() }),
            ..catalog_only.clone()
        };
        assert!(catalog_enabled(None, &catalog_only, &movie("top")));
        assert!(!catalog_enabled(None, &combined, &movie("top")));
        let picked = vec!["movie:top".to_string()];
        assert!(catalog_enabled(Some(&picked), &combined, &movie("top")));
        assert!(!catalog_enabled(Some(&[]), &catalog_only, &movie("top")));
    }

    #[tokio::test]
    async fn catalog_without_skip_rejects_later_pages() {
        let url =
            normalize_addon_url("https://catalog.example.com/cfg", NetworkScope::Public).unwrap();
        let addon = StremioAddon {
            id: "demo".into(),
            name: "Demo".into(),
            url,
            scope: NetworkScope::Public,
            timeout: Duration::from_secs(5),
            from_env: false,
            allow_p2p_engine: false,
            catalogs: None,
            incarnation: 1,
        };
        let transport = Script {
            replies: HashMap::new(),
            seen: Arc::new(Mutex::new(Vec::new())),
        };
        let catalog = CatalogDescriptor {
            type_: "movie".into(),
            id: "top".into(),
            name: "Top".into(),
            supports_skip: false,
        };
        let page = fetch_catalog_page(&transport, &addon, &catalog, 2)
            .await
            .unwrap();
        assert!(page.items.is_empty() && !page.has_more);
        assert!(transport.seen.lock().unwrap().is_empty());
    }
}
