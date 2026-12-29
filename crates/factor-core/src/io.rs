//! Zero-dependency CSV and JSON reading, writing, and formatting utilities.
//!
//! Used by both `factor-core` (for loading benchmark/empirical panels) and
//! `factor-cli` (for emitting structured JSON and CSV reports without external
//! crates).

use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;

use crate::error::{FactorError, Result};
use crate::linalg::Matrix;

/// Configuration for CSV parsing and serialization.
#[derive(Debug, Clone, Copy)]
pub struct CsvConfig {
    /// Column delimiter byte (default `b','`).
    pub delimiter: u8,
    /// Whether the first non-empty row contains column headers (default `true`).
    pub has_header: bool,
    /// Trim leading and trailing ASCII whitespace on unquoted cells (default `true`).
    pub trim_whitespace: bool,
}

impl Default for CsvConfig {
    fn default() -> Self {
        Self {
            delimiter: b',',
            has_header: true,
            trim_whitespace: true,
        }
    }
}

/// In-memory tabular CSV representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvTable {
    /// Optional header column names.
    pub headers: Vec<String>,
    /// Data rows; each row holds cell strings.
    pub rows: Vec<Vec<String>>,
}

impl CsvTable {
    /// Number of data rows (excluding header).
    pub fn nrows(&self) -> usize {
        self.rows.len()
    }

    /// Number of columns (from headers if present, otherwise first row).
    pub fn ncols(&self) -> usize {
        if !self.headers.is_empty() {
            self.headers.len()
        } else {
            self.rows.first().map_or(0, Vec::len)
        }
    }

    /// Look up the 0-based column index matching `name` in the CSV header.
    pub fn col_index(&self, name: &str) -> Result<usize> {
        self.headers.iter().position(|h| h == name).ok_or_else(|| {
            FactorError::invalid_parameter("column", name, "column name not found in CSV header")
        })
    }

    /// Extract column `col` as string slices (owned `Vec<String>`).
    pub fn col_str(&self, col: usize) -> Result<Vec<String>> {
        if col >= self.ncols() {
            return Err(FactorError::dimension_mismatch(
                "CsvTable::col_str",
                format!("col < {}", self.ncols()),
                format!("col {col}"),
            ));
        }
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let cell = row.get(col).ok_or_else(|| {
                FactorError::parse_error(
                    r_idx + 1,
                    col + 1,
                    format!("row has only {} columns", row.len()),
                )
            })?;
            out.push(cell.clone());
        }
        Ok(out)
    }

    /// Extract and parse column `col` as finite `f64` values.
    pub fn col_f64(&self, col: usize) -> Result<Vec<f64>> {
        if col >= self.ncols() {
            return Err(FactorError::dimension_mismatch(
                "CsvTable::col_f64",
                format!("col < {}", self.ncols()),
                format!("col {col}"),
            ));
        }
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let cell = row.get(col).ok_or_else(|| {
                FactorError::parse_error(
                    r_idx + 1,
                    col + 1,
                    format!("row has only {} columns", row.len()),
                )
            })?;
            let val: f64 = cell.parse().map_err(|_| {
                FactorError::parse_error(
                    r_idx + 1,
                    col + 1,
                    format!("failed to parse '{cell}' as f64"),
                )
            })?;
            if !val.is_finite() {
                return Err(FactorError::non_finite(
                    "CsvTable::col_f64",
                    r_idx,
                    col,
                    val,
                ));
            }
            out.push(val);
        }
        Ok(out)
    }

    /// Extract and parse column `col` as `i64` values.
    pub fn col_i64(&self, col: usize) -> Result<Vec<i64>> {
        if col >= self.ncols() {
            return Err(FactorError::dimension_mismatch(
                "CsvTable::col_i64",
                format!("col < {}", self.ncols()),
                format!("col {col}"),
            ));
        }
        let mut out = Vec::with_capacity(self.rows.len());
        for (r_idx, row) in self.rows.iter().enumerate() {
            let cell = row.get(col).ok_or_else(|| {
                FactorError::parse_error(
                    r_idx + 1,
                    col + 1,
                    format!("row has only {} columns", row.len()),
                )
            })?;
            let val: i64 = cell.parse().map_err(|_| {
                FactorError::parse_error(
                    r_idx + 1,
                    col + 1,
                    format!("failed to parse '{cell}' as i64"),
                )
            })?;
            out.push(val);
        }
        Ok(out)
    }

    /// Convert all cells of the table into a numeric [`Matrix`], optionally
    /// skipping leading identifier columns (e.g., ticker or date column).
    pub fn to_numeric_matrix(&self, skip_cols: usize) -> Result<Matrix> {
        let nrows = self.nrows();
        let total_cols = self.ncols();
        if nrows == 0 {
            return Err(FactorError::insufficient_observations(
                1,
                0,
                "CsvTable::to_numeric_matrix",
            ));
        }
        if skip_cols >= total_cols {
            return Err(FactorError::invalid_parameter(
                "skip_cols",
                format!("{skip_cols}"),
                format!("must be strictly less than column count {total_cols}"),
            ));
        }
        let ncols = total_cols - skip_cols;
        let mut data = Vec::with_capacity(nrows * ncols);
        for (r_idx, row) in self.rows.iter().enumerate() {
            if row.len() != total_cols {
                return Err(FactorError::parse_error(
                    r_idx + 1,
                    row.len(),
                    format!("expected {total_cols} columns, found {}", row.len()),
                ));
            }
            for (c_idx, cell) in row.iter().enumerate().skip(skip_cols) {
                let val: f64 = cell.parse().map_err(|_| {
                    FactorError::parse_error(
                        r_idx + 1,
                        c_idx + 1,
                        format!("failed to parse '{cell}' as f64"),
                    )
                })?;
                if !val.is_finite() {
                    return Err(FactorError::non_finite(
                        "CsvTable::to_numeric_matrix",
                        r_idx,
                        c_idx - skip_cols,
                        val,
                    ));
                }
                data.push(val);
            }
        }
        Matrix::from_vec(nrows, ncols, data)
    }
}

/// Parse a single CSV line handling RFC-4180 double-quoted fields.
fn parse_csv_line(line: &str, delimiter: u8, trim: bool, line_num: usize) -> Result<Vec<String>> {
    let bytes = line.as_bytes();
    let mut fields = Vec::new();
    let mut i = 0;
    let len = bytes.len();

    loop {
        if trim {
            while i < len && bytes[i] != delimiter && (bytes[i] == b' ' || bytes[i] == b'\t') {
                i += 1;
            }
        }
        if i < len && bytes[i] == b'"' {
            i += 1;
            let mut field = String::new();
            let mut closed = false;
            while i < len {
                if bytes[i] == b'"' {
                    if i + 1 < len && bytes[i + 1] == b'"' {
                        field.push('"');
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    let ch = line[i..].chars().next().ok_or_else(|| {
                        FactorError::parse_error(line_num, i + 1, "invalid UTF-8 boundary")
                    })?;
                    field.push(ch);
                    i += ch.len_utf8();
                }
            }
            if !closed {
                return Err(FactorError::parse_error(
                    line_num,
                    i + 1,
                    "unterminated quoted CSV field",
                ));
            }
            while i < len && bytes[i] != delimiter {
                if !bytes[i].is_ascii_whitespace() {
                    return Err(FactorError::parse_error(
                        line_num,
                        i + 1,
                        "unexpected character after closing quote",
                    ));
                }
                i += 1;
            }
            fields.push(field);
        } else {
            let start = i;
            while i < len && bytes[i] != delimiter {
                i += 1;
            }
            let raw = &line[start..i];
            fields.push(if trim {
                raw.trim().to_string()
            } else {
                raw.to_string()
            });
        }

        if i < len && bytes[i] == delimiter {
            i += 1;
        } else {
            break;
        }
    }

    Ok(fields)
}

/// Parse CSV text into a [`CsvTable`].
pub fn parse_csv(input: &str, config: CsvConfig) -> Result<CsvTable> {
    let mut headers = Vec::new();
    let mut rows = Vec::new();
    let mut expected_cols: Option<usize> = None;

    for (idx, raw_line) in input.lines().enumerate() {
        let line_num = idx + 1;
        let line = raw_line.trim_end_matches('\r');
        let line = if line_num == 1 {
            line.strip_prefix('\u{feff}').unwrap_or(line)
        } else {
            line
        };
        if line.trim().is_empty() {
            continue;
        }
        let parsed = parse_csv_line(line, config.delimiter, config.trim_whitespace, line_num)?;
        if let Some(exp) = expected_cols {
            if parsed.len() != exp {
                return Err(FactorError::parse_error(
                    line_num,
                    parsed.len(),
                    format!(
                        "inconsistent column count: expected {exp}, got {}",
                        parsed.len()
                    ),
                ));
            }
        } else {
            expected_cols = Some(parsed.len());
        }

        if config.has_header && headers.is_empty() && rows.is_empty() {
            headers = parsed;
        } else {
            rows.push(parsed);
        }
    }

    Ok(CsvTable { headers, rows })
}

/// Stream-parse CSV lines from any [`BufRead`] source into a [`CsvTable`].
pub fn read_csv_reader<R: BufRead>(mut reader: R, config: CsvConfig) -> Result<CsvTable> {
    let mut headers = Vec::new();
    let mut rows = Vec::new();
    let mut expected_cols: Option<usize> = None;
    let mut line_buf = String::new();
    let mut line_num = 0usize;

    loop {
        line_buf.clear();
        let bytes_read = reader.read_line(&mut line_buf)?;
        if bytes_read == 0 {
            break;
        }
        line_num += 1;
        let line = line_buf.trim_end_matches(['\r', '\n']);
        let line = if line_num == 1 {
            line.strip_prefix('\u{feff}').unwrap_or(line)
        } else {
            line
        };
        if line.trim().is_empty() {
            continue;
        }
        let parsed = parse_csv_line(line, config.delimiter, config.trim_whitespace, line_num)?;
        if let Some(exp) = expected_cols {
            if parsed.len() != exp {
                return Err(FactorError::parse_error(
                    line_num,
                    parsed.len(),
                    format!(
                        "inconsistent column count: expected {exp}, got {}",
                        parsed.len()
                    ),
                ));
            }
        } else {
            expected_cols = Some(parsed.len());
        }

        if config.has_header && headers.is_empty() && rows.is_empty() {
            headers = parsed;
        } else {
            rows.push(parsed);
        }
    }

    Ok(CsvTable { headers, rows })
}

/// Read and stream-parse a CSV file from disk using a buffered reader.
pub fn read_csv_file(path: &Path, config: CsvConfig) -> Result<CsvTable> {
    let file = File::open(path)?;
    let reader = BufReader::new(file);
    read_csv_reader(reader, config)
}

/// Constant-memory row-by-row streaming CSV reader over any [`BufRead`] source.
#[derive(Debug)]
pub struct CsvStreamReader<R: BufRead> {
    reader: R,
    config: CsvConfig,
    headers: Vec<String>,
    expected_cols: Option<usize>,
    line_buf: String,
    line_num: usize,
}

impl<R: BufRead> CsvStreamReader<R> {
    /// Initialize a streaming CSV reader, consuming the header line immediately
    /// if `config.has_header` is `true`.
    pub fn new(mut reader: R, config: CsvConfig) -> Result<Self> {
        let mut headers = Vec::new();
        let mut expected_cols = None;
        let mut line_buf = String::new();
        let mut line_num = 0usize;

        if config.has_header {
            loop {
                line_buf.clear();
                let n = reader.read_line(&mut line_buf)?;
                if n == 0 {
                    break;
                }
                line_num += 1;
                let line = line_buf.trim_end_matches(['\r', '\n']);
                let line = if line_num == 1 {
                    line.strip_prefix('\u{feff}').unwrap_or(line)
                } else {
                    line
                };
                if line.trim().is_empty() {
                    continue;
                }
                let parsed =
                    parse_csv_line(line, config.delimiter, config.trim_whitespace, line_num)?;
                expected_cols = Some(parsed.len());
                headers = parsed;
                break;
            }
        }

        Ok(Self {
            reader,
            config,
            headers,
            expected_cols,
            line_buf,
            line_num,
        })
    }

    /// Parsed header column names (empty if `has_header == false`).
    pub fn headers(&self) -> &[String] {
        &self.headers
    }

    /// Read and parse the next non-empty CSV data row, or `Ok(None)` at EOF.
    pub fn next_row(&mut self) -> Result<Option<Vec<String>>> {
        loop {
            self.line_buf.clear();
            let bytes_read = self.reader.read_line(&mut self.line_buf)?;
            if bytes_read == 0 {
                return Ok(None);
            }
            self.line_num += 1;
            let line = self.line_buf.trim_end_matches(['\r', '\n']);
            let line = if self.line_num == 1 {
                line.strip_prefix('\u{feff}').unwrap_or(line)
            } else {
                line
            };
            if line.trim().is_empty() {
                continue;
            }
            let parsed = parse_csv_line(
                line,
                self.config.delimiter,
                self.config.trim_whitespace,
                self.line_num,
            )?;
            if let Some(exp) = self.expected_cols {
                if parsed.len() != exp {
                    return Err(FactorError::parse_error(
                        self.line_num,
                        parsed.len(),
                        format!(
                            "inconsistent column count: expected {exp}, got {}",
                            parsed.len()
                        ),
                    ));
                }
            } else {
                self.expected_cols = Some(parsed.len());
            }
            return Ok(Some(parsed));
        }
    }

    /// Read and parse the next CSV data row as finite `f64` values (skipping `skip_cols` leading ID columns).
    pub fn next_f64_row(&mut self, skip_cols: usize) -> Result<Option<Vec<f64>>> {
        let Some(row) = self.next_row()? else {
            return Ok(None);
        };
        if skip_cols >= row.len() {
            return Err(FactorError::invalid_parameter(
                "skip_cols",
                format!("{skip_cols}"),
                format!("must be strictly less than column count {}", row.len()),
            ));
        }
        let mut out = Vec::with_capacity(row.len() - skip_cols);
        for (c_idx, cell) in row.iter().enumerate().skip(skip_cols) {
            let val: f64 = cell.parse().map_err(|_| {
                FactorError::parse_error(
                    self.line_num,
                    c_idx + 1,
                    format!("failed to parse '{cell}' as f64"),
                )
            })?;
            if !val.is_finite() {
                return Err(FactorError::non_finite(
                    "CsvStreamReader::next_f64_row",
                    self.line_num,
                    c_idx - skip_cols,
                    val,
                ));
            }
            out.push(val);
        }
        Ok(Some(out))
    }
}

/// Serialize a [`Matrix`] to CSV text with optional column headers and full
/// `f64` precision (`{:.12e}` or `{:.10}` formatting).
pub fn matrix_to_csv(matrix: &Matrix, headers: Option<&[String]>) -> Result<String> {
    if let Some(hdrs) = headers {
        if hdrs.len() != matrix.ncols() {
            return Err(FactorError::dimension_mismatch(
                "matrix_to_csv",
                format!("{} headers", matrix.ncols()),
                format!("{} headers", hdrs.len()),
            ));
        }
    }
    let mut out = String::new();
    if let Some(hdrs) = headers {
        for (j, h) in hdrs.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&escape_csv_cell(h));
        }
        out.push('\n');
    }
    for i in 0..matrix.nrows() {
        for j in 0..matrix.ncols() {
            if j > 0 {
                out.push(',');
            }
            let v = matrix.get(i, j)?;
            if v == 0.0 {
                out.push_str("0.0");
            } else {
                out.push_str(&format!("{v}"));
            }
        }
        out.push('\n');
    }
    Ok(out)
}

/// Write a [`Matrix`] directly to a CSV file on disk.
pub fn write_matrix_csv(path: &Path, matrix: &Matrix, headers: Option<&[String]>) -> Result<()> {
    let csv = matrix_to_csv(matrix, headers)?;
    fs::write(path, csv)?;
    Ok(())
}

/// Escape a single CSV cell if it contains commas, quotes, or newlines.
pub fn escape_csv_cell(cell: &str) -> String {
    if cell.contains(',') || cell.contains('"') || cell.contains('\n') || cell.contains('\r') {
        let escaped = cell.replace('"', "\"\"");
        format!("\"{escaped}\"")
    } else {
        cell.to_string()
    }
}

/// Minimal zero-dependency JSON value tree for deterministic serialization.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    /// JSON `null`.
    Null,
    /// JSON boolean (`true` or `false`).
    Bool(bool),
    /// JSON finite IEEE-754 number (non-finite numbers serialize as `null`).
    Number(f64),
    /// JSON integer.
    Int(i64),
    /// JSON UTF-8 string.
    String(String),
    /// JSON array.
    Array(Vec<JsonValue>),
    /// Ordered JSON object preserving key insertion order.
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    /// Construct a [`JsonValue::Array`] from a slice of `f64`.
    pub fn from_f64_slice(values: &[f64]) -> Self {
        Self::Array(values.iter().copied().map(Self::Number).collect())
    }

    /// Serialize into compact RFC-8259 JSON text.
    pub fn to_compact_string(&self) -> String {
        let mut buf = String::new();
        self.write_fmt(&mut buf, None, 0);
        buf
    }

    /// Serialize into indented pretty-printed RFC-8259 JSON text.
    pub fn to_pretty_string(&self, indent_spaces: usize) -> String {
        let mut buf = String::new();
        self.write_fmt(&mut buf, Some(indent_spaces), 0);
        buf
    }

    fn write_fmt(&self, out: &mut String, indent: Option<usize>, depth: usize) {
        match self {
            Self::Null => out.push_str("null"),
            Self::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Self::Int(n) => out.push_str(&n.to_string()),
            Self::Number(x) => {
                if x.is_finite() {
                    if *x == 0.0 {
                        out.push_str("0.0");
                    } else {
                        out.push_str(&format!("{x}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            Self::String(s) => {
                out.push('"');
                escape_json_into(s, out);
                out.push('"');
            }
            Self::Array(items) => {
                out.push('[');
                if !items.is_empty() {
                    for (idx, item) in items.iter().enumerate() {
                        if idx > 0 {
                            out.push(',');
                        }
                        if let Some(step) = indent {
                            out.push('\n');
                            push_spaces(out, (depth + 1) * step);
                        }
                        item.write_fmt(out, indent, depth + 1);
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        push_spaces(out, depth * step);
                    }
                }
                out.push(']');
            }
            Self::Object(entries) => {
                out.push('{');
                if !entries.is_empty() {
                    for (idx, (k, v)) in entries.iter().enumerate() {
                        if idx > 0 {
                            out.push(',');
                        }
                        if let Some(step) = indent {
                            out.push('\n');
                            push_spaces(out, (depth + 1) * step);
                        }
                        out.push('"');
                        escape_json_into(k, out);
                        out.push_str(if indent.is_some() { "\": " } else { "\":" });
                        v.write_fmt(out, indent, depth + 1);
                    }
                    if let Some(step) = indent {
                        out.push('\n');
                        push_spaces(out, depth * step);
                    }
                }
                out.push('}');
            }
        }
    }
}

fn push_spaces(out: &mut String, count: usize) {
    for _ in 0..count {
        out.push(' ');
    }
}

/// Append a JSON-escaped string body (without surrounding quotes) to `out`.
pub fn escape_json_into(s: &str, out: &mut String) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
}
