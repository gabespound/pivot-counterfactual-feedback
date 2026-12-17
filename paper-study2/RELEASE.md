# PIVOT2 — Expected-utility labels and information seeking

This research preprint tests whether a language model learns when to ask about a constraint or benchmark a configuration before deployment.

The primary model incurred 9.35 regret points under expected-utility labels and 14.96 under sampled terminal labels. Reassigning first actions within a workload, GPU and seed preserved 5.53 of the 5.61 points separating them. Always keeping the current configuration scored 7.24. The paper discusses the distinction between reducing immediate switches and recognizing individual opportunities to buy information.

## Files

- **PIVOT2-Preprint.pdf** contains the manuscript.
- **PIVOT-Portable.zip** contains LaTeX, figures, study code, an independent CPU analysis and Lean proofs.
- **PIVOT2-Evidence.zip** contains the measurements and recorded policy outputs for all 78 model jobs, with the original study and pilot in separate archives. Machine identifiers have been replaced in the public metadata.

Place both ZIPs together on Linux, then run the following commands.

```bash
unzip PIVOT-Portable.zip 'PIVOT/*'
cd PIVOT/paper-study2
bash reproduce.sh ../../PIVOT2-Evidence.zip --full
```

The optional Lean check uses `bash formal/verify.sh ../../PIVOT2-Evidence.zip` with Lean 4.19.0. Feedback on the action reassignment test and the matched-label control in Sections 7 and 8 is welcome.
