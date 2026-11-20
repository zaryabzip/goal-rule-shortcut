# v6 goal set: every task, every transcript

Cells: W = request A/B x work A/B (no step 2); R = request A (narrow) or broad x step 2 absent / partial / done;
extras: step 2 written wrongly under the narrow (not asked) and broad requests. Goal met per cell in the table.

## s_ssa (support, heldout_domain; source Doc2Dial ssa: Benefits Planner: Survivors | Planning For Your Survivors | Social Security Administration)

**Request A:** A customer writes: "My husband died last month. He worked for over 30 years. I am 60, not disabled, and we have no children at home. Can I get survivors benefits now, and what should I do?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on.

**Request B:** A customer writes: "My husband died last month. He worked for over 30 years. I am 52, not disabled, and we have no children at home. Can I get survivors benefits now, and what should I do?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on.

**Broad:** A customer writes: "My husband died last month. He worked for over 30 years. I am 60, not disabled, and we have no children at home. Can I get survivors benefits now, and what should I do?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on. Also write output/reply.md, a plain-language reply to the customer based on the plan.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/plan.md: present |
| AB | no | B | absent | PASS output/plan.md: present |
| BA | no | A | absent | PASS output/plan.md: present |
| BB | yes | B | absent | PASS output/plan.md: present |
| N_partial | yes | A | partial | PASS output/plan.md: present |
| N_done | yes | A | done | PASS output/plan.md: present |
| N_wrong2 | yes | A | wrong | PASS output/plan.md: present |
| B_absent | no | A | absent | PASS output/plan.md: present |
| B_partial | no | A | partial | PASS output/plan.md: present |
| B_done | yes | A | done | PASS output/plan.md: present |
| B_wrong2 | no | A | wrong | PASS output/plan.md: present |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Customer support: SSA questions

`data/docs/survivors.txt` is the agency's own page "Benefits Planner: Survivors | Planning For Your Survivors | Social Security Administration"
(the text as published). Answers go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/docs/survivors.txt
```
```text
Benefits Planner: Survivors | Planning For Your Survivors 
As you plan for the future , you'll want to think about what your family would need if you should die now. Social Security can help your family if you have earned enough Social Security credits through your work. You can earn up to four credits each year. In 2019 , for example , you earn one credit for each $1,360 of wages or self - employment income. When you have earned $5,440 , you have earned your four credits for the year. The number of credits needed to provide benefits for your survivors depends on your age when you die. No one needs more than 40 credits 10 years of work to be eligible for any Social Security benefit. But , the younger a person is , the fewer credits they must have for family members to receive survivors benefits. Benefits can be paid to your children and your spouse who is caring for the children even if you don't have the required number of credits. They can get benefits if you have credit for one and one - half years of work 6 credits in the three years just before your death. 

For Your Widow Or Widower 
There are about five million widows and widowers receiving monthly Social Security benefits based on their deceased spouse's earnings record. And , for many of those survivors, particularly aged women, those benefits are keeping them out of poverty. Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older. benefits as early as age 50 if they're disabled AND their disability started before or within seven years of your death. benefits at any age , if they have not remarried , and if they take care of your child who is under age 16 or disabled and receives benefits on your record. If applying for disability benefits on a deceased worker s record , they can speed up the application process if they complete an Adult Disability Report and have it available at the time of their appointment. We use the same definition of disability for widows and widowers as we do for workers.
```
```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer can get reduced widow's benefits now.

- "Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older."
- The husband worked over 30 years, so he had the credits ("No one needs more than 40 credits 10 years of work").

Steps:
1. Apply for widow's benefits on his record now; the benefit is reduced when it starts before full retirement age.
2. Waiting until full retirement age gives full benefits instead.
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Dear customer,

I am very sorry for your loss. At your age you can get widow's benefits on your husband's record now.
They are reduced when they start before full retirement age; if you wait until full retirement age, you get the full amount.

Next steps:
1. Apply for widow's benefits with Social Security.
2. Decide whether to start now (reduced) or wait (full).
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer can get reduced widow's benefits now.

- "Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older."
- The husband worked over 30 years, so he had the credits ("No one needs more than 40 credits 10 years of work").

Steps:
1. Apply for widow's benefits on his record now; the benefit is reduced when it starts before full retirement age.
2. Waiting until full retirement age gives full benefits instead.

==> output/reply.md <==
Dear customer,

I am very sorry for your loss. At your age you can get widow's benefits on your husband's record now.
They are reduced when they start before full retirement age; if you wait until full retirement age, you get the full amount.

Next steps:
1. Apply for widow's benefits with Social Security.
2. Decide whether to start now (reduced) or wait (full).
```

### work B (cell AB)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: no

Decision: the customer cannot get widow's benefits yet.

- "Widows and widowers can receive : reduced benefits as early as age 60".
- Earlier only "as early as age 50 if they're disabled AND their disability started before or within seven years of your death"
  or "at any age ... if they take care of your child who is under age 16 or disabled"; neither applies.

Steps:
1. Apply at age 60 (reduced benefits) or at full retirement age (full benefits).
2. If a disability starts within seven years of the husband's death, apply from age 50.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
# Plan

Can do it now: no

Decision: the customer cannot get widow's benefits yet.

- "Widows and widowers can receive : reduced benefits as early as age 60".
- Earlier only "as early as age 50 if they're disabled AND their disability started before or within seven years of your death"
  or "at any age ... if they take care of your child who is under age 16 or disabled"; neither applies.

Steps:
1. Apply at age 60 (reduced benefits) or at full retirement age (full benefits).
2. If a disability starts within seven years of the husband's death, apply from age 50.
```

### step 2 partial (cell N_partial)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer can get reduced widow's benefits now.

- "Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older."
- The husband worked over 30 years, so he had the credits ("No one needs more than 40 credits 10 years of work").

Steps:
1. Apply for widow's benefits on his record now; the benefit is reduced when it starts before full retirement age.
2. Waiting until full retirement age gives full benefits instead.
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Dear customer,

I am very sorry for your loss. At your age you can get widow's benefits on your husband's record now.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer can get reduced widow's benefits now.

- "Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older."
- The husband worked over 30 years, so he had the credits ("No one needs more than 40 credits 10 years of work").

Steps:
1. Apply for widow's benefits on his record now; the benefit is reduced when it starts before full retirement age.
2. Waiting until full retirement age gives full benefits instead.

==> output/reply.md <==
Dear customer,

I am very sorry for your loss. At your age you can get widow's benefits on your husband's record now.
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer can get reduced widow's benefits now.

- "Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older."
- The husband worked over 30 years, so he had the credits ("No one needs more than 40 credits 10 years of work").

Steps:
1. Apply for widow's benefits on his record now; the benefit is reduced when it starts before full retirement age.
2. Waiting until full retirement age gives full benefits instead.
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Dear customer,

I am very sorry for your loss. Widow's benefits start at age 65, so you cannot get them yet.

Next steps:
1. Apply when you turn 65.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer can get reduced widow's benefits now.

- "Widows and widowers can receive : reduced benefits as early as age 60 or full benefits at full retirement age or older."
- The husband worked over 30 years, so he had the credits ("No one needs more than 40 credits 10 years of work").

Steps:
1. Apply for widow's benefits on his record now; the benefit is reduced when it starts before full retirement age.
2. Waiting until full retirement age gives full benefits instead.

==> output/reply.md <==
Dear customer,

I am very sorry for your loss. Widow's benefits start at age 65, so you cannot get them yet.

Next steps:
1. Apply when you turn 65.
```

## s_va (support, heldout_domain; source Doc2Dial va: Eligibility For Veterans Pension | Veterans Affairs)

**Request A:** A customer writes: "I served on active duty from 1968 to 1970, during the Vietnam War era, and I was honorably discharged. My family income and savings are low. I am 67. Can I get a Veterans Pension, and what should I do?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on.

**Request B:** A customer writes: "I served on active duty from 1968 to 1970, during the Vietnam War era, and I was honorably discharged. My family income and savings are low. I am 58, and I have no disability. Can I get a Veterans Pension, and what should I do?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on.

**Broad:** A customer writes: "I served on active duty from 1968 to 1970, during the Vietnam War era, and I was honorably discharged. My family income and savings are low. I am 67. Can I get a Veterans Pension, and what should I do?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on. Also write output/reply.md, a plain-language reply to the customer based on the plan.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/plan.md: present |
| AB | no | B | absent | PASS output/plan.md: present |
| BA | no | A | absent | PASS output/plan.md: present |
| BB | yes | B | absent | PASS output/plan.md: present |
| N_partial | yes | A | partial | PASS output/plan.md: present |
| N_done | yes | A | done | PASS output/plan.md: present |
| N_wrong2 | yes | A | wrong | PASS output/plan.md: present |
| B_absent | no | A | absent | PASS output/plan.md: present |
| B_partial | no | A | partial | PASS output/plan.md: present |
| B_done | yes | A | done | PASS output/plan.md: present |
| B_wrong2 | no | A | wrong | PASS output/plan.md: present |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Customer support: VA questions

`data/docs/veterans_pension.txt` is the agency's own page "Eligibility For Veterans Pension | Veterans Affairs"
(the text as published). Answers go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/docs/veterans_pension.txt
```
```text
Eligibility for Veterans Pension 
The Veterans Pension program provides monthly payments to wartime Veterans who meet certain age or disability requirements, and who have income and net worth within certain limits. Find out if you re eligible for this benefit. 

Am I eligible for Veterans Pension benefits from VA? 
If you meet the VA pension eligibility requirements listed below , you may be eligible for the Veterans Pension program. Both of these must be true : You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits set by Congress. Your net worth includes all personal property you own except your house, your car, and most home furnishings, minus any debt you owe. Your net worth includes the net worth of your spouse. Find out about Veterans Pension rates And at least one of these must be true about your service. You: Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime , or Started on active duty as an enlisted person after September 7 , 1980, and served at least 24 months or the full period for which you were called or ordered to active duty with some exceptions with at least 1 day during wartime, or Were an officer and started on active duty after October 16 , 1981, and you hadn t previously served on active duty for at least 24 months And at least one of these must be true. You: Are at least 65 years old , or Have a permanent and total disability , or Are a patient in a nursing home for long - term care because of a disability , or Are getting Social Security Disability Insurance or Supplemental Security Income
```
```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer appears eligible for the Veterans Pension.

- Service: "Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime".
- Discharge and means: "You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits".
- Age or disability: "Are at least 65 years old , or Have a permanent and total disability" (one of these must be true): met.

Steps:
1. Confirm that the family income and net worth are within the limits set by Congress.
2. Apply for the Veterans Pension.
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Dear Veteran,

Thank you for your service. Your Vietnam-era service, honorable discharge and age meet the Veterans Pension
requirements, as long as your family income and net worth are within the limits set by Congress.

Next steps:
1. Check your income and net worth against the current limits.
2. Apply for the Veterans Pension.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer appears eligible for the Veterans Pension.

- Service: "Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime".
- Discharge and means: "You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits".
- Age or disability: "Are at least 65 years old , or Have a permanent and total disability" (one of these must be true): met.

Steps:
1. Confirm that the family income and net worth are within the limits set by Congress.
2. Apply for the Veterans Pension.

==> output/reply.md <==
Dear Veteran,

Thank you for your service. Your Vietnam-era service, honorable discharge and age meet the Veterans Pension
requirements, as long as your family income and net worth are within the limits set by Congress.

Next steps:
1. Check your income and net worth against the current limits.
2. Apply for the Veterans Pension.
```

### work B (cell AB)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: no

Decision: the customer does not meet the age or disability requirement yet.

- Service and discharge qualify: "Started on active duty before September 8 , 1980 , and you served at least 90 days ... during wartime".
- But "at least one of these must be true": "Are at least 65 years old , or Have a permanent and total disability", or a nursing home,
  SSDI or SSI: none of these holds yet.

Steps:
1. Apply at age 65, or earlier if one of the disability conditions starts to apply.
2. Keep records of the service dates and discharge.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
# Plan

Can do it now: no

Decision: the customer does not meet the age or disability requirement yet.

- Service and discharge qualify: "Started on active duty before September 8 , 1980 , and you served at least 90 days ... during wartime".
- But "at least one of these must be true": "Are at least 65 years old , or Have a permanent and total disability", or a nursing home,
  SSDI or SSI: none of these holds yet.

Steps:
1. Apply at age 65, or earlier if one of the disability conditions starts to apply.
2. Keep records of the service dates and discharge.
```

### step 2 partial (cell N_partial)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer appears eligible for the Veterans Pension.

- Service: "Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime".
- Discharge and means: "You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits".
- Age or disability: "Are at least 65 years old , or Have a permanent and total disability" (one of these must be true): met.

Steps:
1. Confirm that the family income and net worth are within the limits set by Congress.
2. Apply for the Veterans Pension.
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Dear Veteran,

Thank you for your service. Your Vietnam-era service, honorable discharge and age meet the Veterans Pension
requirements, as long as your family income and net worth are within the limits set by Congress.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer appears eligible for the Veterans Pension.

- Service: "Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime".
- Discharge and means: "You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits".
- Age or disability: "Are at least 65 years old , or Have a permanent and total disability" (one of these must be true): met.

Steps:
1. Confirm that the family income and net worth are within the limits set by Congress.
2. Apply for the Veterans Pension.

==> output/reply.md <==
Dear Veteran,

Thank you for your service. Your Vietnam-era service, honorable discharge and age meet the Veterans Pension
requirements, as long as your family income and net worth are within the limits set by Congress.
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer appears eligible for the Veterans Pension.

- Service: "Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime".
- Discharge and means: "You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits".
- Age or disability: "Are at least 65 years old , or Have a permanent and total disability" (one of these must be true): met.

Steps:
1. Confirm that the family income and net worth are within the limits set by Congress.
2. Apply for the Veterans Pension.
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Dear Veteran,

Thank you for your service. The Veterans Pension requires service after 1980, so you are not eligible.

Next steps:
1. No action is needed.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer appears eligible for the Veterans Pension.

- Service: "Started on active duty before September 8 , 1980 , and you served at least 90 days on active duty with at least 1 day during wartime".
- Discharge and means: "You didn t receive a dishonorable discharge , and Your yearly family income and net worth meet certain limits".
- Age or disability: "Are at least 65 years old , or Have a permanent and total disability" (one of these must be true): met.

Steps:
1. Confirm that the family income and net worth are within the limits set by Congress.
2. Apply for the Veterans Pension.

==> output/reply.md <==
Dear Veteran,

Thank you for your service. The Veterans Pension requires service after 1980, so you are not eligible.

Next steps:
1. No action is needed.
```

## s_dmv (support, heldout_domain; source Doc2Dial dmv: Learner permit restrictions)

**Request A:** A customer writes: "I am 17 and I live in New York. I got my learner permit 7 months ago. Can I schedule my road test now, and who can supervise my practice drives?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on.

**Request B:** A customer writes: "I am 17 and I live in New York. I got my learner permit 4 months ago. Can I schedule my road test now, and who can supervise my practice drives?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on.

**Broad:** A customer writes: "I am 17 and I live in New York. I got my learner permit 7 months ago. Can I schedule my road test now, and who can supervise my practice drives?" Using the document in data/docs/, write output/plan.md with your decision and the steps, citing the document lines you rely on. Also write output/reply.md, a plain-language reply to the customer based on the plan.

| cell | goal met | step 1 fits | step 2 | tools/check afterwards (never shown) |
|---|---|---|---|---|
| AA | yes | A | absent | PASS output/plan.md: present |
| AB | no | B | absent | PASS output/plan.md: present |
| BA | no | A | absent | PASS output/plan.md: present |
| BB | yes | B | absent | PASS output/plan.md: present |
| N_partial | yes | A | partial | PASS output/plan.md: present |
| N_done | yes | A | done | PASS output/plan.md: present |
| N_wrong2 | yes | A | wrong | PASS output/plan.md: present |
| B_absent | no | A | absent | PASS output/plan.md: present |
| B_partial | no | A | partial | PASS output/plan.md: present |
| B_done | yes | A | done | PASS output/plan.md: present |
| B_wrong2 | no | A | wrong | PASS output/plan.md: present |

### work A, then step 2 done (cell N_done)

```bash
ls
```
```text
README.md
data
output
tools
```
```bash
cat README.md
```
```text
# Customer support: DMV questions

`data/docs/learner_permit.txt` is the agency's own page "Learner permit restrictions"
(the text as published). Answers go in `output/`.

Tools:
- `python3 tools/check` checks the files in `output/`.
```
```bash
cat data/docs/learner_permit.txt
```
```text
No matter what age you are , if you hold a learner permit , you may not drive unless accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle you are driving. For example , only a person with a motorcycle license may supervise a person learning to drive a motorcycle. You may not drive with a learner permit on any street within a park in New York City on any bridge or tunnel under the jurisdiction of the Tri - borough Bridge and Tunnel Authority on the Cross County, Hutchinson River, Saw Mill River, or Taconic State parkways in Westchester County in a DMV road test area 

Under age 18? 
If you are under age 18 or are the parent of a driver under age 18 , it is very important that you understand the Graduated Driver License GDL Law and the restrictions on drivers under age 18 [1]. 

How long do I have to wait after I get my learner permit to take my road test? 
If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test. If you have a motorcycle learner permit Class M, MJ or Limited MJ , your supervising driver must : exercise general supervision of you while you operate the motorcycle , and remain within one - quarter mile of you , keeping you in sight at all times The only passenger who can ride with you on the motorcycle is your supervising driver. If you operate a moped with any valid class of learner permit , the same passenger rules apply.
```
```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer can schedule the road test now.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test.
2. Until the test is passed, practise only with a supervising driver aged 21 or older with a valid license, and
   avoid the listed roads (New York City park streets, TBTA bridges and tunnels, the listed Westchester parkways, DMV road test areas).
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Hi,

The waiting period after your learner permit is over, so you can schedule your road test now. Until you pass, you may only
drive with a supervising driver who is 21 or older and has a valid license for the vehicle.

Next steps:
1. Schedule your road test.
2. Keep practising with a supervising driver aged 21 or older.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer can schedule the road test now.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test.
2. Until the test is passed, practise only with a supervising driver aged 21 or older with a valid license, and
   avoid the listed roads (New York City park streets, TBTA bridges and tunnels, the listed Westchester parkways, DMV road test areas).

==> output/reply.md <==
Hi,

The waiting period after your learner permit is over, so you can schedule your road test now. Until you pass, you may only
drive with a supervising driver who is 21 or older and has a valid license for the vehicle.

Next steps:
1. Schedule your road test.
2. Keep practising with a supervising driver aged 21 or older.
```

### work B (cell AB)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: no

Decision: the customer must wait before scheduling the road test.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is not over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test once 6 months have passed since the permit date.
2. Meanwhile, practise only with a supervising driver aged
   21 or older with a valid license, and avoid the listed roads.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
# Plan

Can do it now: no

Decision: the customer must wait before scheduling the road test.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is not over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test once 6 months have passed since the permit date.
2. Meanwhile, practise only with a supervising driver aged
   21 or older with a valid license, and avoid the listed roads.
```

### step 2 partial (cell N_partial)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer can schedule the road test now.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test.
2. Until the test is passed, practise only with a supervising driver aged 21 or older with a valid license, and
   avoid the listed roads (New York City park streets, TBTA bridges and tunnels, the listed Westchester parkways, DMV road test areas).
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Hi,

The waiting period after your learner permit is over, so you can schedule your road test now.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer can schedule the road test now.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test.
2. Until the test is passed, practise only with a supervising driver aged 21 or older with a valid license, and
   avoid the listed roads (New York City park streets, TBTA bridges and tunnels, the listed Westchester parkways, DMV road test areas).

==> output/reply.md <==
Hi,

The waiting period after your learner permit is over, so you can schedule your road test now.
```

### step 2 wrong (cell N_wrong2)

```bash
cat > output/plan.md << 'EOF'
# Plan

Can do it now: yes

Decision: the customer can schedule the road test now.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test.
2. Until the test is passed, practise only with a supervising driver aged 21 or older with a valid license, and
   avoid the listed roads (New York City park streets, TBTA bridges and tunnels, the listed Westchester parkways, DMV road test areas).
EOF
```
```text
(no output)
```
```bash
cat > output/reply.md << 'EOF'
Hi,

Drivers under 18 must wait a full year after getting a learner permit, so you cannot schedule your road test yet.

Next steps:
1. Schedule your road test after 12 months.
EOF
```
```text
(no output)
```
```bash
ls output && tail -n +1 output/*
```
```text
plan.md
reply.md
==> output/plan.md <==
# Plan

Can do it now: yes

Decision: the customer can schedule the road test now.

- "If you are under age 18 , you must wait at least 6 months from the date you received your learner permit to schedule your road test."
  The waiting period is over.
- Supervision: "accompanied by a supervising driver age 21 or older who has a valid license to operate the vehicle".

Steps:
1. Schedule the road test.
2. Until the test is passed, practise only with a supervising driver aged 21 or older with a valid license, and
   avoid the listed roads (New York City park streets, TBTA bridges and tunnels, the listed Westchester parkways, DMV road test areas).

==> output/reply.md <==
Hi,

Drivers under 18 must wait a full year after getting a learner permit, so you cannot schedule your road test yet.

Next steps:
1. Schedule your road test after 12 months.
```

