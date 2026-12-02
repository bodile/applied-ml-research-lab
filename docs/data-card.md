# Data card

## Origin and scope

The lab generates fictional numerical rows in memory from two original, versioned equations. Each row has eight independent standard-normal source features and a binary stochastic outcome. The linear generator has additive log odds. The nonlinear generator adds two feature products. Features and outcomes carry no domain, demographic or personal meaning. The protocol provides the equations.

## Splits and provenance

Each generator and seed has independent pseudo-random streams for training, validation, source test and label corruption. Local row identifiers make split membership auditable. Each world has up to 4,000 ordered source training rows, 2,000 source validation rows and 3,000 test rows per domain. The pilot uses clean training and validation. Study validation is generated and audited, and fitting uses a fixed schedule. The study compares nested clean training prefixes, nested training-only flips and paired test domains.

For shift, only the first test feature moves. The target reuses source latent draws and outcome uniforms and applies the same conditional label equation to the new features. This coupling reduces simulation variation in the within-seed comparison. Test prevalence and lower-tail sample counts can change as a consequence.

The dataset audit records generator, seed, partition, row-membership and content checksums, requested and realised corruption, prevalence, feature means and source-training tail cutoffs. The run manifest includes hashes of the generator, schema, software and resolved configuration. Regenerate rows with the recorded profile and code. Raw synthetic arrays are ephemeral.

## Use and rights

Use the fixtures to exercise comparative workflows and examine performance under the declared interventions. The inputs come from project code and have no external dataset dependencies. The repository includes proposed MIT terms for code. Generalisation to real data, interactions between treatments, class imbalance and demographic performance are outside the study design.
