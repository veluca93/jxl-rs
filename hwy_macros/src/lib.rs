// Copyright (c) the JPEG XL Project Authors. All rights reserved.
//
// Use of this source code is governed by a BSD-style
// license that can be found in the LICENSE file.

use std::iter::FromIterator;

use proc_macro::{Delimiter, Group, Ident, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

mod specialize;

pub(crate) fn err(span: Span, msg: &str) -> TokenStream {
    let mut inner = TokenStream::new();
    let mut lit = Literal::string(msg);
    lit.set_span(span);
    inner.extend([TokenTree::Literal(lit)]);
    let mut call = Group::new(Delimiter::Parenthesis, inner);
    call.set_span(span);
    let mut out = TokenStream::new();
    out.extend([
        TokenTree::Ident(Ident::new("compile_error", span)),
        TokenTree::Punct(Punct::new('!', Spacing::Alone)),
        TokenTree::Group(call),
        TokenTree::Punct(Punct::new(';', Spacing::Alone)),
    ]);
    out
}

pub(crate) fn ts(trees: impl IntoIterator<Item = TokenTree>) -> TokenStream {
    TokenStream::from_iter(trees)
}

pub(crate) fn flatten_none(stream: TokenStream) -> Vec<TokenTree> {
    fn go(stream: TokenStream, out: &mut Vec<TokenTree>) {
        for tt in stream {
            if let TokenTree::Group(g) = &tt
                && g.delimiter() == Delimiter::None
            {
                go(g.stream(), out);
            } else {
                out.push(tt);
            }
        }
    }
    let mut out = Vec::new();
    go(stream, &mut out);
    out
}

pub(crate) fn is_ident(tt: &TokenTree, kw: &str) -> bool {
    matches!(tt, TokenTree::Ident(id) if id.to_string() == kw)
}

pub(crate) fn is_punct(tt: &TokenTree, ch: char) -> bool {
    matches!(tt, TokenTree::Punct(p) if p.as_char() == ch)
}

pub(crate) fn span_of(toks: &[TokenTree]) -> Span {
    toks.first().map_or_else(Span::call_site, TokenTree::span)
}

pub(crate) fn path_tokens(span: Span, segments: &[&str]) -> Vec<TokenTree> {
    let mut out = Vec::new();
    for seg in segments {
        out.push(TokenTree::Punct(Punct::new(':', Spacing::Joint)));
        out.push(TokenTree::Punct(Punct::new(':', Spacing::Alone)));
        out.push(TokenTree::Ident(Ident::new(seg, span)));
    }
    out
}

pub(crate) fn paren(span: Span, inner: TokenStream) -> TokenTree {
    let mut g = Group::new(Delimiter::Parenthesis, inner);
    g.set_span(span);
    TokenTree::Group(g)
}

pub(crate) fn bracket(span: Span, inner: TokenStream) -> TokenTree {
    let mut g = Group::new(Delimiter::Bracket, inner);
    g.set_span(span);
    TokenTree::Group(g)
}

pub(crate) fn brace(span: Span, inner: TokenStream) -> TokenTree {
    let mut g = Group::new(Delimiter::Brace, inner);
    g.set_span(span);
    TokenTree::Group(g)
}

pub(crate) fn attr_first_ident(attr_toks: &[TokenTree]) -> Option<String> {
    let [_, TokenTree::Group(g)] = attr_toks else {
        return None;
    };
    let inner = flatten_none(g.stream());
    match inner.first() {
        Some(TokenTree::Ident(id)) => Some(id.to_string()),
        _ => None,
    }
}

pub(crate) fn parse_outer_attrs(toks: &[TokenTree], pos: &mut usize) -> Vec<Vec<TokenTree>> {
    let mut attrs = Vec::new();
    while *pos + 1 < toks.len()
        && is_punct(&toks[*pos], '#')
        && matches!(&toks[*pos + 1], TokenTree::Group(g) if g.delimiter() == Delimiter::Bracket)
    {
        attrs.push(toks[*pos..*pos + 2].to_vec());
        *pos += 2;
    }
    attrs
}

pub(crate) fn is_fat_arrow(toks: &[TokenTree], pos: usize) -> bool {
    matches!(
        (toks.get(pos), toks.get(pos + 1)),
        (Some(TokenTree::Punct(a)), Some(TokenTree::Punct(b)))
            if a.as_char() == '=' && a.spacing() == Spacing::Joint && b.as_char() == '>'
    )
}

pub(crate) fn split_top_level_commas(toks: &[TokenTree]) -> Vec<&[TokenTree]> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut angle_depth = 0usize;
    let mut i = 0;
    while i < toks.len() {
        if is_arrow(toks, i) || is_fat_arrow(toks, i) {
            i += 2;
            continue;
        }
        match &toks[i] {
            TokenTree::Punct(p) if p.as_char() == '<' => angle_depth += 1,
            TokenTree::Punct(p) if p.as_char() == '>' => {
                angle_depth = angle_depth.saturating_sub(1)
            }
            TokenTree::Punct(p) if p.as_char() == ',' && angle_depth == 0 => {
                if start < i {
                    parts.push(&toks[start..i]);
                }
                start = i + 1;
            }
            _ => {}
        }
        i += 1;
    }
    if start < toks.len() {
        parts.push(&toks[start..]);
    }
    parts
}

pub(crate) fn find_single_colon(toks: &[TokenTree]) -> Option<usize> {
    let mut angle_depth = 0usize;
    let mut i = 0;
    while i < toks.len() {
        if is_arrow(toks, i) || is_fat_arrow(toks, i) {
            i += 2;
            continue;
        }
        if is_punct(&toks[i], '<') {
            angle_depth += 1;
        } else if is_punct(&toks[i], '>') {
            angle_depth = angle_depth.saturating_sub(1);
        } else if is_punct(&toks[i], ':') {
            if toks.get(i + 1).is_some_and(|n| is_punct(n, ':')) {
                i += 2;
                continue;
            }
            if angle_depth == 0 {
                return Some(i);
            }
        }
        i += 1;
    }
    None
}

fn default_inline_attr(has_inline: bool, span: Span) -> TokenStream {
    if has_inline {
        return TokenStream::new();
    }
    let body: TokenStream = [
        TokenTree::Ident(Ident::new("cfg_attr", span)),
        paren(
            span,
            "any(target_arch = \"x86_64\", target_arch = \"aarch64\", target_arch = \"wasm32\"), inline(always)"
                .parse()
                .unwrap(),
        ),
    ]
    .into_iter()
    .collect();
    ts([
        TokenTree::Punct(Punct::new('#', Spacing::Alone)),
        bracket(span, body),
    ])
}

pub(crate) enum GenericKind<'a> {
    Lifetime(&'a Ident),
    Type(&'a Ident),
    Const(&'a Ident),
}

pub(crate) struct GenericParam<'a> {
    pub(crate) tokens: &'a [TokenTree],
    pub(crate) kind: GenericKind<'a>,
}

pub(crate) fn parse_generics<'a>(
    toks: &'a [TokenTree],
    pos: &mut usize,
) -> Result<Vec<GenericParam<'a>>, TokenStream> {
    if !toks.get(*pos).is_some_and(|t| is_punct(t, '<')) {
        return Ok(Vec::new());
    }
    let open_span = toks[*pos].span();
    let start = *pos + 1;
    let mut depth = 1usize;
    let mut i = start;
    while i < toks.len() {
        if is_arrow(toks, i) || is_fat_arrow(toks, i) {
            i += 2;
            continue;
        }
        if is_punct(&toks[i], '<') {
            depth += 1;
        } else if is_punct(&toks[i], '>') {
            depth -= 1;
            if depth == 0 {
                break;
            }
        }
        i += 1;
    }
    if depth != 0 {
        return Err(err(open_span, "unclosed `<` in generic parameter list"));
    }
    *pos = i + 1;

    let mut params = Vec::new();
    for raw in split_top_level_commas(&toks[start..i]) {
        if is_punct(&raw[0], '\'') {
            let Some(TokenTree::Ident(id)) = raw.get(1) else {
                return Err(err(span_of(raw), "expected lifetime identifier after `'`"));
            };
            params.push(GenericParam {
                tokens: raw,
                kind: GenericKind::Lifetime(id),
            });
        } else if is_ident(&raw[0], "const") {
            let Some(TokenTree::Ident(id)) = raw.get(1) else {
                return Err(err(span_of(raw), "expected identifier after `const`"));
            };
            params.push(GenericParam {
                tokens: raw,
                kind: GenericKind::Const(id),
            });
        } else if let TokenTree::Ident(id) = &raw[0] {
            params.push(GenericParam {
                tokens: raw,
                kind: GenericKind::Type(id),
            });
        } else {
            return Err(err(span_of(raw), "unsupported generic parameter"));
        }
    }
    Ok(params)
}

pub(crate) fn bounded_ty_starts_with(pred: &[TokenTree], ident_str: &str) -> bool {
    // Strip optional `for<'a>` binder before checking the bounded type.
    let mut slice = pred;
    if slice.first().is_some_and(|t| is_ident(t, "for")) {
        slice = &slice[1..];
        if slice.first().is_some_and(|t| is_punct(t, '<')) {
            let mut depth = 1usize;
            let mut j = 1;
            while j < slice.len() && depth > 0 {
                if is_punct(&slice[j], '<') {
                    depth += 1;
                } else if is_punct(&slice[j], '>') {
                    depth -= 1;
                }
                j += 1;
            }
            slice = &slice[j..];
        }
    }
    match slice.first() {
        Some(TokenTree::Ident(id)) => id.to_string() == ident_str,
        _ => false,
    }
}

pub(crate) struct ParsedParam {
    pub(crate) attrs: Vec<Vec<TokenTree>>,
    pub(crate) pat: Vec<TokenTree>,
    pub(crate) ty: Vec<TokenTree>,
}

pub(crate) fn parse_params(
    stream: TokenStream,
    err_span: Span,
) -> Result<Vec<ParsedParam>, TokenStream> {
    let toks = flatten_none(stream);
    let mut out = Vec::new();
    for raw in split_top_level_commas(&toks) {
        let mut idx = 0;
        let attrs = parse_outer_attrs(raw, &mut idx);
        let rest = &raw[idx..];
        let Some(colon) = find_single_colon(rest) else {
            return Err(err(
                span_of(rest.first().map_or(&[], std::slice::from_ref)),
                "expected typed parameter `name: Type` (methods taking `self` are not supported)",
            ));
        };
        let pat = rest[..colon].to_vec();
        let ty = flatten_none(ts(rest[colon + 1..].iter().cloned()));
        if ty.is_empty() {
            return Err(err(err_span, "expected parameter type after `:`"));
        }
        out.push(ParsedParam { attrs, pat, ty });
    }
    Ok(out)
}

pub(crate) fn clean_param_ident(pat: &[TokenTree], idx: usize, fallback_span: Span) -> Ident {
    match pat {
        [TokenTree::Ident(id)] => id.clone(),
        [mut_kw, TokenTree::Ident(id)] if is_ident(mut_kw, "mut") => id.clone(),
        _ => Ident::new(&format!("__simd_arg_{idx}"), fallback_span),
    }
}

pub(crate) fn is_arrow(toks: &[TokenTree], pos: usize) -> bool {
    matches!(
        (toks.get(pos), toks.get(pos + 1)),
        (Some(TokenTree::Punct(a)), Some(TokenTree::Punct(b)))
            if a.as_char() == '-' && a.spacing() == Spacing::Joint && b.as_char() == '>'
    )
}

pub(crate) struct ParsedSimdFn<'a> {
    pub(crate) attrs: Vec<Vec<TokenTree>>,
    pub(crate) vis: &'a [TokenTree],
    pub(crate) fn_name: &'a Ident,
    pub(crate) span: Span,
    pub(crate) generic_params: Vec<GenericParam<'a>>,
    pub(crate) params: Vec<ParsedParam>,
    pub(crate) descr_ty_ident: Ident,
    pub(crate) ret_toks: &'a [TokenTree],
    pub(crate) where_preds: Vec<&'a [TokenTree]>,
    pub(crate) body_group: &'a Group,
}

pub(crate) fn parse_simd_fn<'a>(
    item_toks: &'a [TokenTree],
    macro_name: &str,
) -> Result<ParsedSimdFn<'a>, TokenStream> {
    let mut pos = 0;
    let attrs = parse_outer_attrs(item_toks, &mut pos);

    let vis_start = pos;
    if item_toks.get(pos).is_some_and(|t| is_ident(t, "pub")) {
        pos += 1;
        if matches!(
            item_toks.get(pos),
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis
        ) {
            pos += 1;
        }
    }
    let vis = &item_toks[vis_start..pos];

    if !item_toks.get(pos).is_some_and(|t| is_ident(t, "fn")) {
        return Err(err(
            span_of(&item_toks[pos..]),
            &format!("`#[{macro_name}]` must be applied to a `fn` item"),
        ));
    }
    pos += 1;

    let Some(TokenTree::Ident(fn_name)) = item_toks.get(pos) else {
        return Err(err(span_of(&item_toks[pos..]), "expected function name"));
    };
    let span = fn_name.span();
    pos += 1;

    let generic_params = parse_generics(item_toks, &mut pos)?;

    let Some(TokenTree::Group(params_group)) = item_toks.get(pos) else {
        return Err(err(span, "expected parameter list"));
    };
    if params_group.delimiter() != Delimiter::Parenthesis {
        return Err(err(params_group.span(), "expected parameter list `(...)`"));
    }
    pos += 1;

    let params = parse_params(params_group.stream(), params_group.span())?;
    let Some(first_param) = params.first() else {
        return Err(err(
            params_group.span(),
            "expected first parameter to be the generic SIMD descriptor, e.g. `d: D`",
        ));
    };
    let [TokenTree::Ident(descr_ty_ident)] = first_param.ty.as_slice() else {
        return Err(err(
            span_of(&first_param.ty),
            "expected first parameter type to be the generic `SimdDescriptor` type parameter (e.g. `d: D`)",
        ));
    };
    let descr_ty_ident = descr_ty_ident.clone();
    let descr_ty_str = descr_ty_ident.to_string();
    if !generic_params
        .iter()
        .any(|gp| matches!(gp.kind, GenericKind::Type(id) if id.to_string() == descr_ty_str))
    {
        return Err(err(
            descr_ty_ident.span(),
            &format!("type `{descr_ty_str}` must be a generic type parameter on `{fn_name}`"),
        ));
    }

    let ret_start = pos;
    if is_arrow(item_toks, pos) {
        pos += 2;
        while pos < item_toks.len()
            && !is_ident(&item_toks[pos], "where")
            && !matches!(&item_toks[pos], TokenTree::Group(g) if g.delimiter() == Delimiter::Brace)
        {
            pos += 1;
        }
    }
    let ret_toks = &item_toks[ret_start..pos];

    let mut where_preds = Vec::new();
    if item_toks.get(pos).is_some_and(|t| is_ident(t, "where")) {
        pos += 1;
        let where_start = pos;
        while pos < item_toks.len()
            && !matches!(&item_toks[pos], TokenTree::Group(g) if g.delimiter() == Delimiter::Brace)
        {
            pos += 1;
        }
        where_preds = split_top_level_commas(&item_toks[where_start..pos]);
    }

    let Some(TokenTree::Group(body_group)) = item_toks.get(pos) else {
        return Err(err(span_of(&item_toks[pos..]), "expected function body"));
    };
    if body_group.delimiter() != Delimiter::Brace {
        return Err(err(body_group.span(), "expected function body"));
    }

    Ok(ParsedSimdFn {
        attrs,
        vis,
        fn_name,
        span,
        generic_params,
        params,
        descr_ty_ident,
        ret_toks,
        where_preds,
        body_group,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum DispatchTier {
    Avx512Icl = 0,
    Avx512 = 1,
    Avx = 2,
    Sse42 = 3,
    Neon = 4,
    Simd128 = 5,
    Emu128 = 6,
}

impl DispatchTier {
    const ALL_HW: [Self; 6] = [
        Self::Avx512Icl,
        Self::Avx512,
        Self::Avx,
        Self::Sse42,
        Self::Neon,
        Self::Simd128,
    ];

    fn from_ident(id: &Ident) -> Result<Self, TokenStream> {
        match id.to_string().as_str() {
            "Avx512Icl" | "Avx512IclDescriptor" => Ok(Self::Avx512Icl),
            "Avx512" | "Avx512Descriptor" => Ok(Self::Avx512),
            "Avx" | "AvxDescriptor" => Ok(Self::Avx),
            "Sse42" | "Sse42Descriptor" => Ok(Self::Sse42),
            "Neon" | "NeonDescriptor" => Ok(Self::Neon),
            "Simd128" | "Simd128Descriptor" => Ok(Self::Simd128),
            "Emu128" | "Emu128Descriptor" => Ok(Self::Emu128),
            other => Err(err(
                id.span(),
                &format!(
                    "unknown SIMD descriptor `{other}` in `#[simd_dispatch]`; \
                     expected one of Avx512Icl, Avx512, Avx, Sse42, Neon, Simd128, Emu128"
                ),
            )),
        }
    }

    fn bit(self) -> u8 {
        1u8 << (self as u8)
    }

    fn descriptor_ident(self) -> &'static str {
        match self {
            Self::Avx512Icl => "Avx512IclDescriptor",
            Self::Avx512 => "Avx512Descriptor",
            Self::Avx => "AvxDescriptor",
            Self::Sse42 => "Sse42Descriptor",
            Self::Neon => "NeonDescriptor",
            Self::Simd128 => "Simd128Descriptor",
            Self::Emu128 => "Emu128Descriptor",
        }
    }

    fn arch(self) -> &'static str {
        match self {
            Self::Avx512Icl | Self::Avx512 | Self::Avx | Self::Sse42 => "x86_64",
            Self::Neon => "aarch64",
            Self::Simd128 => "wasm32",
            Self::Emu128 => "",
        }
    }

    fn feature(self) -> &'static str {
        match self {
            Self::Avx512Icl => "avx512icl",
            Self::Avx512 => "avx512",
            Self::Avx => "avx",
            Self::Sse42 => "sse42",
            Self::Neon => "neon",
            Self::Simd128 => "simd128",
            Self::Emu128 => "",
        }
    }

    // Must stay in lockstep with `SimdDescriptor::new()` in `hwy`.
    fn static_target_features(self) -> &'static [&'static str] {
        match self {
            Self::Avx512Icl => &[
                "avx512f",
                "avx512bw",
                "avx512vl",
                "avx512dq",
                "avx512vbmi",
                "avx512vbmi2",
                "avx512bitalg",
                "avx512vpopcntdq",
                "avx2",
                "fma",
                "f16c",
                "bmi1",
                "bmi2",
                "lzcnt",
                "sse4.2",
                "popcnt",
            ],
            Self::Avx512 => &[
                "avx512f", "avx512bw", "avx512vl", "avx512dq", "avx2", "fma", "f16c", "bmi1",
                "bmi2", "lzcnt", "sse4.2", "popcnt",
            ],
            Self::Avx => &[
                "avx2", "fma", "f16c", "bmi1", "bmi2", "lzcnt", "sse4.2", "popcnt",
            ],
            Self::Sse42 => &["sse4.2", "popcnt"],
            Self::Neon => &["neon"],
            Self::Simd128 => &["simd128"],
            Self::Emu128 => &[],
        }
    }

    fn enabled_cond(self, use_crate_features: bool) -> String {
        if use_crate_features {
            format!(
                "all(target_arch = \"{}\", feature = \"{}\")",
                self.arch(),
                self.feature()
            )
        } else {
            format!("target_arch = \"{}\"", self.arch())
        }
    }

    fn static_guaranteed_cond(self, use_crate_features: bool) -> String {
        let mut parts = vec![format!("target_arch = \"{}\"", self.arch())];
        if use_crate_features {
            parts.push(format!("feature = \"{}\"", self.feature()));
        }
        for tf in self.static_target_features() {
            parts.push(format!("target_feature = \"{tf}\""));
        }
        format!("all({})", parts.join(", "))
    }
}

fn parse_tier_list(group: &Group, key_name: &str) -> Result<u8, TokenStream> {
    if group.delimiter() != Delimiter::Bracket {
        return Err(err(
            group.span(),
            &format!("expected `[...]` list for `{key_name}` in `#[simd_dispatch]`"),
        ));
    }
    let toks = flatten_none(group.stream());
    let mut mask = 0u8;
    for part in split_top_level_commas(&toks) {
        let [TokenTree::Ident(id)] = part else {
            return Err(err(
                span_of(part),
                &format!("expected descriptor identifier inside `{key_name} = [...]`"),
            ));
        };
        let tier = DispatchTier::from_ident(id)?;
        if mask & tier.bit() != 0 {
            return Err(err(
                id.span(),
                &format!("duplicate descriptor `{id}` in `{key_name}`"),
            ));
        }
        mask |= tier.bit();
    }
    Ok(mask)
}

struct DispatchConfig {
    dname: Ident,
    use_crate_features: bool,
    hw_mask: u8,
    cold_mask: u8,
}

fn parse_dispatch_attr(attr: TokenStream) -> Result<DispatchConfig, TokenStream> {
    let attr_toks = flatten_none(attr);
    let parts = split_top_level_commas(&attr_toks);
    let Some(([TokenTree::Ident(dname)], rest)) = parts.split_first() else {
        return Err(err(
            span_of(&attr_toks),
            "expected dispatch function identifier, e.g. `#[simd_dispatch(my_fn)]`",
        ));
    };

    let mut seen_descriptors = false;
    let mut seen_cold = false;
    let mut hw_mask = 0u8;
    let mut cold_mask = 0u8;

    for part in rest {
        let [
            TokenTree::Ident(key),
            TokenTree::Punct(eq),
            TokenTree::Group(list),
        ] = part
        else {
            return Err(err(
                span_of(part),
                "expected `descriptors = [...]` or `cold = [...]` in `#[simd_dispatch]`",
            ));
        };
        if eq.as_char() != '=' {
            return Err(err(eq.span(), "expected `=` after option name"));
        }
        match key.to_string().as_str() {
            "descriptors" => {
                if seen_descriptors {
                    return Err(err(key.span(), "duplicate `descriptors` option"));
                }
                seen_descriptors = true;
                hw_mask = parse_tier_list(list, "descriptors")?;
            }
            "cold" => {
                if seen_cold {
                    return Err(err(key.span(), "duplicate `cold` option"));
                }
                seen_cold = true;
                cold_mask = parse_tier_list(list, "cold")?;
            }
            other => {
                return Err(err(
                    key.span(),
                    &format!(
                        "unknown `#[simd_dispatch]` option `{other}`; expected `descriptors` or `cold`"
                    ),
                ));
            }
        }
    }

    Ok(DispatchConfig {
        dname: dname.clone(),
        use_crate_features: !seen_descriptors,
        hw_mask,
        cold_mask,
    })
}

fn cfg_attr_tokens(span: Span, cond: &str) -> Vec<TokenTree> {
    let mut inner = vec![TokenTree::Ident(Ident::new("cfg", span))];
    let cond_ts: TokenStream = cond.parse().expect("valid cfg expression");
    inner.push(paren(span, cond_ts));
    vec![
        TokenTree::Punct(Punct::new('#', Spacing::Alone)),
        bracket(span, ts(inner)),
    ]
}

fn emit_dispatch_call(
    span: Span,
    descr_ty: &str,
    method: &str,
    descr_arg: &Ident,
    call_toks: &[TokenTree],
) -> Vec<TokenTree> {
    let mut out = path_tokens(span, &["hwy", "SimdDescriptor"]);
    out.extend(path_tokens(span, &[method]));
    let inline_attr = vec![
        TokenTree::Punct(Punct::new('#', Spacing::Alone)),
        bracket(
            span,
            ts([
                TokenTree::Ident(Ident::new("inline", span)),
                paren(span, ts([TokenTree::Ident(Ident::new("always", span))])),
            ]),
        ),
    ];
    let mut closure_toks = inline_attr;
    closure_toks.extend([
        TokenTree::Punct(Punct::new('|', Spacing::Alone)),
        TokenTree::Ident(descr_arg.clone()),
        TokenTree::Punct(Punct::new('|', Spacing::Alone)),
    ]);
    closure_toks.extend(call_toks.iter().cloned());

    let mut args = vec![TokenTree::Ident(descr_arg.clone())];
    args.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
    args.extend(closure_toks);
    out.push(paren(span, ts(args)));
    let _ = descr_ty;
    out
}

fn emit_new_descriptor_expr(span: Span, descr_ty: &str) -> Vec<TokenTree> {
    let mut out = vec![TokenTree::Punct(Punct::new('<', Spacing::Alone))];
    out.extend(path_tokens(span, &["hwy", descr_ty]));
    out.push(TokenTree::Ident(Ident::new("as", span)));
    out.extend(path_tokens(span, &["hwy", "SimdDescriptor"]));
    out.push(TokenTree::Punct(Punct::new('>', Spacing::Alone)));
    out.extend(path_tokens(span, &["new"]));
    out.push(paren(span, TokenStream::new()));
    out
}

fn emit_dispatch_body(
    span: Span,
    cfg: &DispatchConfig,
    descr_arg: &Ident,
    call_toks: &[TokenTree],
) -> Vec<TokenTree> {
    let active_hw: Vec<DispatchTier> = DispatchTier::ALL_HW
        .into_iter()
        .filter(|t| cfg.use_crate_features || (cfg.hw_mask & t.bit() != 0))
        .collect();

    let mut body = Vec::new();
    for (idx, &tier) in active_hw.iter().enumerate() {
        let enabled = tier.enabled_cond(cfg.use_crate_features);
        let doms: Vec<String> = active_hw[..idx]
            .iter()
            .filter(|prev| prev.arch() == tier.arch())
            .map(|prev| prev.static_guaranteed_cond(cfg.use_crate_features))
            .collect();
        let cond = match doms.as_slice() {
            [] => enabled,
            [single] => format!("all({enabled}, not({single}))"),
            many => format!("all({enabled}, not(any({})))", many.join(", ")),
        };
        body.extend(cfg_attr_tokens(span, &cond));

        let method = if cfg.cold_mask & tier.bit() != 0 {
            "call_cold"
        } else {
            "call_inlined"
        };
        let mut if_body = vec![TokenTree::Ident(Ident::new("return", span))];
        if_body.extend(emit_dispatch_call(
            span,
            tier.descriptor_ident(),
            method,
            descr_arg,
            call_toks,
        ));
        if_body.push(TokenTree::Punct(Punct::new(';', Spacing::Alone)));

        body.extend([
            TokenTree::Ident(Ident::new("if", span)),
            TokenTree::Ident(Ident::new("let", span)),
            TokenTree::Ident(Ident::new("Some", span)),
            paren(span, ts([TokenTree::Ident(descr_arg.clone())])),
            TokenTree::Punct(Punct::new('=', Spacing::Alone)),
        ]);
        body.extend(emit_new_descriptor_expr(span, tier.descriptor_ident()));
        body.push(brace(span, ts(if_body)));
    }

    let mut emu_block = vec![
        TokenTree::Ident(Ident::new("let", span)),
        TokenTree::Ident(descr_arg.clone()),
        TokenTree::Punct(Punct::new('=', Spacing::Alone)),
    ];
    emu_block.extend(emit_new_descriptor_expr(span, "Emu128Descriptor"));
    emu_block.extend([
        TokenTree::Punct(Punct::new('.', Spacing::Alone)),
        TokenTree::Ident(Ident::new("unwrap", span)),
        paren(span, TokenStream::new()),
        TokenTree::Punct(Punct::new(';', Spacing::Alone)),
    ]);
    emu_block.extend(emit_dispatch_call(
        span,
        "Emu128Descriptor",
        "call_cold",
        descr_arg,
        call_toks,
    ));

    if active_hw.is_empty() {
        body.extend(emu_block);
    } else {
        let all_doms: Vec<String> = active_hw
            .iter()
            .map(|t| t.static_guaranteed_cond(cfg.use_crate_features))
            .collect();
        let dom_cond = if all_doms.len() == 1 {
            all_doms[0].clone()
        } else {
            format!("any({})", all_doms.join(", "))
        };
        body.extend(cfg_attr_tokens(span, &dom_cond));
        body.push(brace(
            span,
            ts([
                TokenTree::Ident(Ident::new("unreachable", span)),
                TokenTree::Punct(Punct::new('!', Spacing::Alone)),
                paren(span, TokenStream::new()),
            ]),
        ));
        body.extend(cfg_attr_tokens(span, &format!("not({dom_cond})")));
        body.push(brace(span, ts(emu_block)));
    }

    body
}

/// Generates a runtime-dispatched wrapper function around a generic SIMD implementation.
///
/// # Example
/// ```ignore
/// #[simd_dispatch(my_op)]
/// fn my_op_simd<D: SimdDescriptor>(d: D, input: &[f32], output: &mut [f32]) {
///     // ...
/// }
/// ```
#[proc_macro_attribute]
pub fn simd_dispatch(attr: TokenStream, item: TokenStream) -> TokenStream {
    match simd_dispatch_impl(attr, item) {
        Ok(tokens) => tokens,
        Err(err_ts) => err_ts,
    }
}

fn simd_dispatch_impl(attr: TokenStream, item: TokenStream) -> Result<TokenStream, TokenStream> {
    let cfg = parse_dispatch_attr(attr)?;
    let dname = &cfg.dname;

    let item_toks = flatten_none(item.clone());
    let parsed = parse_simd_fn(&item_toks, "simd_dispatch")?;
    let has_inline = parsed
        .attrs
        .iter()
        .any(|a| attr_first_ident(a).as_deref() == Some("inline"));
    let descr_ty_str = parsed.descr_ty_ident.to_string();
    let span = parsed.span;
    let kept_where: Vec<&[TokenTree]> = parsed
        .where_preds
        .iter()
        .copied()
        .filter(|pred| !bounded_ty_starts_with(pred, &descr_ty_str))
        .collect();

    // Build generic list for the dispatch wrapper (strip `D`), plus turbofish args for the call.
    let mut dispatch_generic_list: Vec<&[TokenTree]> = Vec::new();
    let mut turbofish: Vec<TokenTree> = Vec::new();
    let mut has_extra_type_or_const = false;
    for gp in &parsed.generic_params {
        match gp.kind {
            GenericKind::Lifetime(_) => dispatch_generic_list.push(gp.tokens),
            GenericKind::Type(id) if id.to_string() == descr_ty_str => {
                if !turbofish.is_empty() {
                    turbofish.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
                }
                turbofish.push(TokenTree::Ident(Ident::new("_", span)));
            }
            GenericKind::Type(id) | GenericKind::Const(id) => {
                has_extra_type_or_const = true;
                dispatch_generic_list.push(gp.tokens);
                if !turbofish.is_empty() {
                    turbofish.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
                }
                turbofish.push(TokenTree::Ident(id.clone()));
            }
        }
    }

    let mut clean_params_inner = Vec::new();
    let mut arg_vals = Vec::new();
    for (idx, param) in parsed.params.iter().skip(1).enumerate() {
        let arg_id = clean_param_ident(&param.pat, idx, span);
        if !clean_params_inner.is_empty() {
            clean_params_inner.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
            arg_vals.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
        }
        for attr in &param.attrs {
            clean_params_inner.extend(attr.iter().cloned());
        }
        clean_params_inner.push(TokenTree::Ident(arg_id.clone()));
        clean_params_inner.push(TokenTree::Punct(Punct::new(':', Spacing::Alone)));
        clean_params_inner.extend(param.ty.iter().cloned());
        arg_vals.push(TokenTree::Ident(arg_id));
    }

    let descr_arg = Ident::new("__d", span);
    let mut call_toks = Vec::new();
    call_toks.push(TokenTree::Ident(parsed.fn_name.clone()));
    if has_extra_type_or_const {
        call_toks.push(TokenTree::Punct(Punct::new(':', Spacing::Joint)));
        call_toks.push(TokenTree::Punct(Punct::new(':', Spacing::Alone)));
        call_toks.push(TokenTree::Punct(Punct::new('<', Spacing::Alone)));
        call_toks.extend(turbofish);
        call_toks.push(TokenTree::Punct(Punct::new('>', Spacing::Alone)));
    }
    let mut call_args = vec![TokenTree::Ident(descr_arg.clone())];
    if !arg_vals.is_empty() {
        call_args.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
        call_args.extend(arg_vals);
    }
    call_toks.push(paren(span, ts(call_args)));

    let fn_body = emit_dispatch_body(span, &cfg, &descr_arg, &call_toks);

    let mut out = default_inline_attr(has_inline, span);
    out.extend(item);

    for attr in parsed.attrs {
        if attr_first_ident(&attr).as_deref() != Some("inline") {
            out.extend(attr);
        }
    }
    out.extend(parsed.vis.iter().cloned());
    out.extend([
        TokenTree::Ident(Ident::new("fn", span)),
        TokenTree::Ident(dname.clone()),
    ]);
    if !dispatch_generic_list.is_empty() {
        out.extend([TokenTree::Punct(Punct::new('<', Spacing::Alone))]);
        for (i, gp) in dispatch_generic_list.iter().enumerate() {
            if i > 0 {
                out.extend([TokenTree::Punct(Punct::new(',', Spacing::Alone))]);
            }
            out.extend((*gp).iter().cloned());
        }
        out.extend([TokenTree::Punct(Punct::new('>', Spacing::Alone))]);
    }
    out.extend([paren(span, ts(clean_params_inner))]);
    out.extend(parsed.ret_toks.iter().cloned());
    if !kept_where.is_empty() {
        out.extend([TokenTree::Ident(Ident::new("where", span))]);
        for (i, pred) in kept_where.iter().enumerate() {
            if i > 0 {
                out.extend([TokenTree::Punct(Punct::new(',', Spacing::Alone))]);
            }
            out.extend((*pred).iter().cloned());
        }
    }
    out.extend([brace(span, ts(fn_body))]);
    Ok(out)
}

/// Dispatches specialized per-ISA implementations inside a generic SIMD function.
///
/// # Example
/// ```ignore
/// #[simd_specialize(
///     Avx512Descriptor => my_op_avx512,
///     AvxDescriptor => my_op_avx,
///     NeonDescriptor => my_op_neon,
/// )]
/// fn my_op<D: SimdDescriptor>(d: D, input: &[f32], output: &mut [f32]) {
///     // Generic fallback body
/// }
/// ```
#[proc_macro_attribute]
pub fn simd_specialize(attr: TokenStream, item: TokenStream) -> TokenStream {
    match specialize::simd_specialize_impl(attr, item) {
        Ok(tokens) => tokens,
        Err(err_ts) => err_ts,
    }
}

/// Generates per-instruction-set `#[test]` functions calling the annotated generic SIMD test.
///
/// # Example
/// ```ignore
/// #[simd_test]
/// fn test_neg<D: SimdDescriptor>(d: D) {
///     // ...
/// }
/// ```
#[proc_macro_attribute]
pub fn simd_test(attr: TokenStream, item: TokenStream) -> TokenStream {
    match simd_test_impl(attr, item) {
        Ok(tokens) => tokens,
        Err(err_ts) => err_ts,
    }
}

fn simd_test_impl(attr: TokenStream, item: TokenStream) -> Result<TokenStream, TokenStream> {
    let attr_toks = flatten_none(attr);
    if !attr_toks.is_empty() {
        return Err(err(
            span_of(&attr_toks),
            "`#[simd_test]` does not accept arguments",
        ));
    }

    let item_toks = flatten_none(item);
    let mut pos = 0;
    let attrs = parse_outer_attrs(&item_toks, &mut pos);
    let (test_attrs, kept_attrs): (Vec<_>, Vec<_>) = attrs.into_iter().partition(|a| {
        matches!(
            attr_first_ident(a).as_deref(),
            Some("ignore" | "should_panic")
        )
    });
    let has_inline = kept_attrs
        .iter()
        .any(|a| attr_first_ident(a).as_deref() == Some("inline"));

    let mut sig_pos = pos;
    if item_toks.get(sig_pos).is_some_and(|t| is_ident(t, "pub")) {
        sig_pos += 1;
        if matches!(
            item_toks.get(sig_pos),
            Some(TokenTree::Group(g)) if g.delimiter() == Delimiter::Parenthesis
        ) {
            sig_pos += 1;
        }
    }
    if !item_toks.get(sig_pos).is_some_and(|t| is_ident(t, "fn")) {
        return Err(err(
            span_of(&item_toks[sig_pos..]),
            "`#[simd_test]` must be applied to a `fn` item",
        ));
    }
    sig_pos += 1;
    let Some(TokenTree::Ident(fn_name)) = item_toks.get(sig_pos) else {
        return Err(err(
            span_of(&item_toks[sig_pos..]),
            "expected test function name",
        ));
    };
    let span = fn_name.span();
    sig_pos += 1;
    let _generics = parse_generics(&item_toks, &mut sig_pos)?;
    let Some(TokenTree::Group(params_group)) = item_toks.get(sig_pos) else {
        return Err(err(span, "expected parameter list"));
    };
    let params = parse_params(params_group.stream(), params_group.span())?;
    if params.len() != 1 {
        return Err(err(
            params_group.span(),
            "`#[simd_test]` function must take a single `d: D` SIMD descriptor parameter",
        ));
    }

    let mut out = TokenStream::new();
    for attr in kept_attrs {
        out.extend(attr);
    }
    out.extend(default_inline_attr(has_inline, span));
    out.extend(item_toks[pos..].iter().cloned());

    let flat_test_attrs: TokenStream = test_attrs.into_iter().flatten().collect();
    let mut macro_args = vec![
        TokenTree::Ident(fn_name.clone()),
        TokenTree::Punct(Punct::new(',', Spacing::Alone)),
        bracket(span, flat_test_attrs),
    ];
    for suffix in [
        "avx512icl",
        "avx512",
        "avx",
        "sse42",
        "neon",
        "simd128",
        "emu128",
    ] {
        macro_args.push(TokenTree::Punct(Punct::new(',', Spacing::Alone)));
        macro_args.push(TokenTree::Ident(Ident::new(
            &format!("{fn_name}_{suffix}"),
            span,
        )));
    }

    out.extend(path_tokens(span, &["hwy", "__simd_test_fns"]));
    out.extend([
        TokenTree::Punct(Punct::new('!', Spacing::Alone)),
        paren(span, ts(macro_args)),
        TokenTree::Punct(Punct::new(';', Spacing::Alone)),
    ]);
    Ok(out)
}
