# GDW v1.0 extract (study dams only)
Source: Global Dam Watch database v1.0 (Lehner et al. 2024, Scientific Data), https://www.globaldamwatch.org,
figshare doi:10.6084/m9.figshare.25988293. Licence CC BY 4.0.
This product incorporates data from the GDW database © Global Dam Watch (2024).

Only the 10 records needed here are redistributed (`gdw_v1_0_study_dams.csv`). The full database must be
downloaded from Global Dam Watch; the authors ask that it not be re-hosted whole.

How to read it:
- CAP_MCM is the "representative" capacity. For US records, CAP_MAX = maximum capacity and CAP_REP = normal capacity.
- None of these columns is the ACTIVE (flood-control) storage used by the simulator; that must come from
  WVER / CWC-KSEB / USACE documents.
- −99 means missing.
