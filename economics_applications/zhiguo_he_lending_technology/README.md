# Information Technology, Information Span, and Loan Pricing (DoubleML)

This example converts a recurring mechanism in Zhiguo He's research into a modern econometric workflow: **technology changes what financial intermediaries know, how transferable that information is, and therefore how they price credit.**

It is inspired by work on:

- information span and credit-market competition,
- specialized lenders,
- technology-driven intermediation,
- open banking and data portability.

## Empirical question

> What is the causal effect of a lender's information-processing technology on loan spreads after flexibly controlling for borrower risk, opacity, lender balance-sheet strength, relationships, and market structure?

The synthetic example uses **Double/Debiased Machine Learning** with random-forest nuisance models. The treatment is `software_it`, interpreted as technology that improves the processing/standardization of borrower information. The outcome is the loan spread.

## Economic distinction: technology is not one scalar

A useful extension of the original mechanisms is to decompose technology into economically different channels:

1. **Span** — how many borrower dimensions can be made hard/transferable.
2. **Precision** — how accurately a given hard signal measures borrower quality.
3. **Communication/relationship technology** — technology that improves soft-information production rather than hardening it.
4. **Distribution technology** — technology that changes originate-to-distribute capacity.

Those channels need not have the same competitive or welfare effect.

## Run

```bash
python economics_applications/zhiguo_he_lending_technology/bank_it_dml.py
```

## Real-data version

A bank/loan panel can combine:

- syndicated or commercial loan terms,
- bank balance sheets,
- lender-borrower relationship histories,
- measures of software/cloud/AI adoption,
- standardized borrower disclosures and ratings,
- local or product-market concentration.

The crucial identification step should come from a credible source of variation in technology adoption (rollout, legacy-system exposure, vendor shock, regulation, data-portability reform, etc.). DML handles rich controls; it does **not** create identification by itself.

## Extensions

- Interact technology with borrower opacity to estimate heterogeneous effects.
- Use `DoubleMLIRM` for a binary adoption treatment.
- Add an IV design for endogenous technology investment.
- Estimate event-study/DML hybrids around a data-infrastructure rollout.
- Separate direct borrower effects from equilibrium competition spillovers.

This folder is an **inspired application, not a replication**, and does not imply author endorsement.

References:
- https://zhiguohe.net/publications/research/
- https://docs.doubleml.org/
