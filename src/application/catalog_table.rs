use std::path::Path;

use super::format::thousands;

/// The human side of `--models`, on stderr (stdout stays the machine
/// channel): one row per cataloged artifact, columns sized to the content so
/// long ids never collapse into their neighbors. Shows whether each artifact
/// is present on disk (`ready` vs `missing`) alongside its quality verdicts.
pub(crate) fn print_catalog_table(entries: &[serde_json::Value]) {
    // Gather rows: id, family, parameters, local presence, artifact filename, quality.
    let rows: Vec<[String; 6]> = entries
        .iter()
        .map(|entry| {
            let path = entry["path"].as_str().unwrap_or("");
            let local = if !path.is_empty() && Path::new(path).exists() {
                "ready"
            } else {
                "missing"
            };
            [
                entry["id"].as_str().unwrap_or("").to_string(),
                entry["family"].as_str().unwrap_or("").to_string(),
                entry["parameters"]
                    .as_u64()
                    .map_or_else(|| "-".to_string(), thousands),
                local.to_string(),
                path.rsplit('/').next().unwrap_or(path).to_string(),
                entry["quality"]
                    .as_array()
                    .map(|items| {
                        items
                            .iter()
                            .filter_map(|v| v.as_str())
                            .collect::<Vec<_>>()
                            .join(", ")
                    })
                    .unwrap_or_else(|| "-".to_string()),
            ]
        })
        .collect();

    // Column widths from content; headers set the floor.
    let width = |column: usize| rows.iter().map(|row| row[column].len()).max().unwrap_or(0);
    let id_w = width(0).max("ID".len());
    let family_w = width(1).max("FAMILY".len());
    let params_w = width(2).max("PARAMS".len());
    let local_w = width(3).max("LOCAL".len());
    let artifact_w = width(4).max("ARTIFACT".len());

    // Families and on-disk counts so the header tells the whole story at a glance.
    let mut families: Vec<&String> = Vec::new();
    for family in rows.iter().map(|row| &row[1]) {
        if !families.contains(&family) {
            families.push(family);
        }
    }
    let ready_count = rows.iter().filter(|row| row[3] == "ready").count();

    let family_word = if families.len() == 1 {
        "family"
    } else {
        "families"
    };
    let artifact_word = if rows.len() == 1 {
        "artifact"
    } else {
        "artifacts"
    };
    eprintln!(
        "\nTrained models -- {} {artifact_word} ({ready_count} on disk) in {} {family_word}",
        rows.len(),
        families.len()
    );
    if rows.is_empty() {
        eprintln!("  (catalog is empty)");
        return;
    }
    let header = format!(
        "  {id:<id_w$}  {family:<family_w$}  {params:>params_w$}  {local:<local_w$}  {artifact:<artifact_w$}  QUALITY",
        id = "ID",
        family = "FAMILY",
        params = "PARAMS",
        local = "LOCAL",
        artifact = "ARTIFACT",
    );
    eprintln!("{header}");
    eprintln!("  {}", "-".repeat(header.len().saturating_sub(2)));
    for row in &rows {
        eprintln!(
            "  {:<id_w$}  {:<family_w$}  {:>params_w$}  {:<local_w$}  {:<artifact_w$}  {}",
            row[0], row[1], row[2], row[3], row[4], row[5],
        );
    }
}
