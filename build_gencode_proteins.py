import re
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
from Bio import SeqIO

# --- Paths ---
GENOME_FA = "gencode_data/GRCh38.primary_assembly.genome.fa"
GTF_FILE = "gencode_data/gencode.v50.2wayconspseudos.gtf"
PROT_FA = "gencode_data/gencode.v50.pc_translations.fa"
OUT_CSV = "gencode_pseudogene_translations.csv"
PAD = 100  # bp padding around pseudogene locus


def align_pair(task):
    pg_id, parent_id, dna, prot = task
    if not dna or not prot:
        return None

    with tempfile.NamedTemporaryFile("w", suffix=".fa") as f_dna, \
         tempfile.NamedTemporaryFile("w", suffix=".fa") as f_prot:
        f_dna.write(f">{pg_id}\n{dna}\n")
        f_dna.flush()
        f_prot.write(f">{parent_id}\n{prot}\n")
        f_prot.flush()

        res = subprocess.run(
            ["miniprot", "--gff", "--trans", f_dna.name, f_prot.name],
            capture_output=True, text=True,
        )

    sta_seq = None
    identity, frameshifts, stops = None, 0, 0
    for line in res.stdout.splitlines():
        if line.startswith("##STA\t") and sta_seq is None:
            sta_seq = line.split("\t")[1].strip()
        elif not line.startswith("#") and "\tmRNA\t" in line and identity is None:
            attrs = line.split("\t")[8]
            m_id = re.search(r"Identity=([0-9.]+)", attrs)
            m_fs = re.search(r"Frameshift=(\d+)", attrs)
            m_st = re.search(r"StopCodon=(\d+)", attrs)
            identity = float(m_id.group(1)) if m_id else None
            frameshifts = int(m_fs.group(1)) if m_fs else 0
            stops = int(m_st.group(1)) if m_st else 0

    if not sta_seq:
        return None

    # Remove miniprot frameshift markers (!) and build both stop-free variants
    clean_no_fs = sta_seq.replace("!", "")
    seq_stripped = clean_no_fs.replace("*", "")
    seq_truncated = clean_no_fs.split("*")[0]

    return {
        "pseudogene_id": pg_id,
        "parent_id": parent_id,
        "identity": identity,
        "n_frameshifts": frameshifts,
        "n_stops": stops,
        "raw_sta_seq": sta_seq,
        "seq_stripped": seq_stripped,
        "seq_truncated": seq_truncated,
    }


def main():
    # 1. Load parent proteins: map ENSG (no version) -> longest protein isoform
    print("Loading parent proteins...")
    parents = {}
    for rec in SeqIO.parse(PROT_FA, "fasta"):
        parts = rec.id.split("|")
        if len(parts) >= 3:
            ensg = parts[2].split(".")[0]
            seq = str(rec.seq)
            if ensg not in parents or len(seq) > len(parents[ensg]):
                parents[ensg] = seq

    print(f"Loaded {len(parents)} unique parent genes.")

    # 2. Parse 2-way consensus GTF
    print("Parsing GTF...")
    records = []
    with open(GTF_FILE) as f:
        for line in f:
            if line.startswith("#"):
                continue
            cols = line.strip().split("\t")
            if cols[2] != "transcript":
                continue
            chrom, start, end, strand, attrs = cols[0], int(cols[3]), int(cols[4]), cols[6], cols[8]

            pg_match = re.search(r'gene_id "([^"]+)"', attrs)
            parent_match = re.search(r'parent_id "(ENSG\d+)', attrs)

            if pg_match and parent_match:
                parent_ensg = parent_match.group(1)
                if parent_ensg in parents:
                    records.append({
                        "pseudogene_id": pg_match.group(1),
                        "parent_id": parent_ensg,
                        "chrom": chrom,
                        "start": max(0, start - 1 - PAD),
                        "end": end + PAD,
                        "strand": strand,
                    })

    df_loci = pd.DataFrame(records).drop_duplicates(subset=["pseudogene_id"])
    print(f"Found {len(df_loci)} pseudogenes with matching parent proteins.")

    # 3. Extract all pseudogene DNA sequences in one bedtools call
    bed_path = "gencode_data/loci.bed"
    dna_fa = "gencode_data/loci.fa"
    df_loci.assign(score=0)[
        ["chrom", "start", "end", "pseudogene_id", "score", "strand"]
    ].to_csv(bed_path, sep="\t", header=False, index=False)

    subprocess.run(
        ["bedtools", "getfasta", "-s", "-nameOnly", "-fi", GENOME_FA, "-bed", bed_path, "-fo", dna_fa],
        check=True,
    )

    dna_seqs = {rec.id.split("(")[0]: str(rec.seq) for rec in SeqIO.parse(dna_fa, "fasta")}

    # 4. Run 1-to-1 miniprot alignments in parallel
    tasks = [
        (row["pseudogene_id"], row["parent_id"], dna_seqs.get(row["pseudogene_id"]), parents.get(row["parent_id"]))
        for row in df_loci.to_dict("records")
    ]

    print(f"Running miniprot alignments for {len(tasks)} pairs...")
    with ProcessPoolExecutor() as ex:
        results = [r for r in ex.map(align_pair, tasks) if r is not None]

    out_df = pd.DataFrame(results)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"Done! Saved {len(out_df)} translated pseudogenes to {OUT_CSV}.")


if __name__ == "__main__":
    main()