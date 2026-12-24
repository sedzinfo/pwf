# -*- coding: utf-8 -*-
"""
The datasets of rwf (R's data(package = "rwf"): df_admission, df_insurance,
...), as pandas data frames.

load_dataset("insurance") (or "df_insurance") reads the CSV shipped with
pwf the way rwf's data were read in R, utils::read.csv: "NA" is missing,
empty text stays an empty string, and a column whose values are all
numbers (blanks counting as missing) is numeric. df_ocean is
tab-delimited (R's read.delim).

Besides rwf's datasets, pwf ships infert and iris (R's datasets package)
and thurstonianIRT's triplets (tirt_triplets) for its examples.

DATASET_DOCS holds the help page of each dataset (rwf's, from its DATA.R;
R's for the extra data) and describe_dataset() gives it as text; the help
site has a page per dataset built from it.
"""
from importlib import resources
from pathlib import Path

import pandas as pd

DATASETS = ["admission", "automotive_data", "blood_pressure", "co2", "crop_yield", "difficile", "insurance",
            "ocean", "personality", "responses", "responses_state", "sexual_comp", "titanic"]
EXTRA_DATASETS = ["infert", "iris", "tirt_triplets"]

# rwf's help pages of its datasets (rwf's DATA.R roxygen, in Markdown): title, description, format
# with a line per column, details, source and references
DATASET_DOCS = {
    "admission": {
        "title": "Admission Data",
        "description": ("This data set contains hypothetical information about graduate "
                        "admission, including GRE scores, GPA, and the ranking of the "
                        "undergraduate institution. The UCLA Statistical Consulting Group "
                        "made it up for its example of logistic regression."),
        "format": "A data frame with 400 rows and 4 variables:",
        "source": ("UCLA Statistical Consulting Group, Logit Regression: R Data Analysis "
                   "Examples, file binary.csv, "
                   "<https://stats.oarc.ucla.edu/r/dae/logit-regression/>. rwf downloaded it "
                   "from Corey Bryant's [Data-sets repository]"
                   "(https://github.com/Corey-Bryant/Data-sets) (researchpy). License: none; "
                   "UCLA allows copying and redistribution for nonprofit purposes, with "
                   "credit."),
        "columns": [
            ("admit", "Binary variable indicating admission (0=No, 1=Yes)"),
            ("gre", "GRE (Graduate Record Examination) score"),
            ("gpa", "Grade Point Average"),
            ("rank", "Ranking of the undergraduate institution (1=highest, 4=lowest)"),
        ],
    },
    "automotive_data": {
        "title": "Automotive Data",
        "description": ("This data set contains a range of automotive information including "
                        "engine location, dimensions, weight, engine type, number of "
                        "cylinders, and other specifications."),
        "format": ("A data frame with 205 rows and 26 variables. Missing values (? in the "
                   "source) are NA: normalized-losses (41 rows), bore, stroke and price (4 "
                   "each), and num-of-doors, horsepower and peak-rpm (2 each)."),
        "source": ("Schlimmer, J. (1985). Automobile [Data set]. UCI Machine Learning "
                   "Repository. <https://doi.org/10.24432/C5B01C>. License: CC BY 4.0. rwf "
                   "downloaded it from Corey Bryant's [Data-sets repository]"
                   "(https://github.com/Corey-Bryant/Data-sets) (researchpy), "
                   "which took it from the copy of Ramakrishnan Srinivasan on "
                   "[Kaggle](https://www.kaggle.com/toramky/automobile-dataset)."),
        "columns": [
            ("symboling", "Insurance risk rating, from -3 (probably pretty safe) to +3 (risky)"),
            ("normalized-losses",
             "Relative average loss payment per insured vehicle year, normalized within the "
             "size class of the car (65-256)"),
            ("make", "Make of the vehicle"),
            ("fuel-type", "Type of fuel used (e.g., gas, diesel)"),
            ("aspiration", "Aspiration type (e.g., std, turbo)"),
            ("num-of-doors", "Number of doors (e.g., two, four)"),
            ("body-style", "Body style (e.g., sedan, hatchback, wagon)"),
            ("drive-wheels", "Drive wheels (e.g., fwd, rwd, 4wd)"),
            ("engine-location", "Location of the engine (e.g., front, rear)"),
            ("wheel-base", "Wheelbase of the vehicle in inches"),
            ("length", "Length of the vehicle in inches"),
            ("width", "Width of the vehicle in inches"),
            ("height", "Height of the vehicle in inches"),
            ("curb-weight", "Curb weight of the vehicle in pounds"),
            ("engine-type", "Type of engine (e.g., dohc, ohcv, ohc, l)"),
            ("num-of-cylinders", "Number of cylinders in the engine"),
            ("engine-size", "Size of the engine in cubic inches"),
            ("fuel-system", "Fuel system used (e.g., mpfi, 2bbl, mfi, 1bbl)"),
            ("bore", "Diameter of the cylinders in the engine"),
            ("stroke", "Stroke length of the engine"),
            ("compression-ratio", "Compression ratio of the engine"),
            ("horsepower", "Horsepower generated by the engine"),
            ("peak-rpm", "Peak RPM of the engine"),
            ("city-mpg", "Miles per gallon in the city"),
            ("highway-mpg", "Miles per gallon on the highway"),
            ("price", "Price of the vehicle"),
        ],
    },
    "blood_pressure": {
        "title": "Blood Pressure Data",
        "description": ("This data set contains fictional blood pressure readings for patients "
                        "before and after a certain treatment or intervention."),
        "format": "A data frame with 120 rows and 5 variables:",
        "source": ("StataCorp, bpwide.dta (\"fictional blood-pressure data\"), an example "
                   "data set of the Stata manuals, "
                   "<https://www.stata-press.com/data/r15/bpwide.dta>. rwf downloaded it from "
                   "Corey Bryant's [Data-sets repository]"
                   "(https://github.com/Corey-Bryant/Data-sets) (researchpy). License: none; "
                   "the terms of StataCorp's site allow use, copying and distribution for "
                   "informational purposes only, with its copyright notice."),
        "columns": [
            ("patient", "Unique identifier for each patient"),
            ("sex", "Sex of the patient (e.g., Male, Female)"),
            ("agegrp", "Age group of the patient (30-45, 46-59, 60+)"),
            ("bp_before", "Blood pressure reading before the intervention"),
            ("bp_after", "Blood pressure reading after the intervention"),
        ],
    },
    "co2": {
        "title": "Carbon Dioxide Uptake in Grass Plants",
        "description": ("The CO2 data frame has 84 rows and 5 columns of data from an "
                        "experiment on the cold tolerance of the grass species Echinochloa "
                        "crus-galli."),
        "format": "A data frame with 84 rows and 5 variables:",
        "details": ("Grouped formulas like `uptake ~ conc | Plant` are useful in lattice "
                    "graphics and mixed-effect models. The vertical bar (`|`) separates the "
                    "grouping variable. This allows modeling or plotting the response "
                    "(`uptake`) versus the predictor (`conc`) within each level of `Plant`."),
        "source": ("R's `datasets::CO2`, read from a CSV file, so its factors are character "
                   "here. License: GPL-2 | GPL-3 (part of R). Potvin, C., Lechowicz, M. J. "
                   "and Tardif, S. (1990) “The statistical analysis of ecophysiological "
                   "response curves obtained from experiments involving repeated measures”, "
                   "Ecology, 71, 1389–1400. <https://doi.org/10.2307/1938276>. Pinheiro, J. C. "
                   "and Bates, D. M. (2000) Mixed-effects Models in S and S-PLUS, Springer."),
        "columns": [
            ("Plant",
             "a character vector giving a unique identifier for each plant (Qn1 to Qn3, Qc1 "
             "to Qc3, Mn1 to Mn3, Mc1 to Mc3; an ordered factor in `datasets::CO2`). Used as a "
             "grouping factor."),
            ("Type", "a character vector, Quebec or Mississippi, giving the origin of the plant"),
            ("Treatment", "a character vector, nonchilled or chilled"),
            ("conc", "a numeric vector of ambient carbon dioxide concentrations (µL/L)"),
            ("uptake", "a numeric vector of carbon dioxide uptake rates (in µmol/m²/sec)"),
        ],
    },
    "crop_yield": {
        "title": "Crop Yield Data",
        "description": ("This data set contains information about crop yields based on "
                        "different fertilizer types and water conditions."),
        "format": "A data frame with 20 rows and 3 variables:",
        "source": ("Simulated data (not real), made by Corey Bryant, the author of researchpy, "
                   "in his Data-sets repository, <https://github.com/Corey-Bryant/Data-sets>. "
                   "License: none stated."),
        "columns": [
            ("Fert", "Type of fertilizer used (A or B)"),
            ("Water", "Watering condition (High or Low)"),
            ("Yield", "Crop yield (in unspecified units)"),
        ],
    },
    "difficile": {
        "title": "Difficile Data",
        "description": ("This data set contains fictional information about the impact of "
                        "different doses of Viagra on libido: the example of one-way ANOVA in "
                        "Field, Miles and Field (2012)."),
        "format": "A data frame with 15 rows and 3 variables:",
        "source": ("Field, A., Miles, J., & Field, Z. (2012). *Discovering statistics using "
                   "R*. Sage. Chapter 10, file Viagra.dat. Andy Field also publishes these "
                   "values under GPL-3, as `puppies` in his R package discovr "
                   "(<https://github.com/profandyfield/discovr>). rwf downloaded them from "
                   "Corey Bryant's [Data-sets repository]"
                   "(https://github.com/Corey-Bryant/Data-sets) (researchpy). License: GPL-3 "
                   "(discovr)."),
        "columns": [
            ("person", "Unique identifier for each person"),
            ("dose", "Dose received (1=placebo, 2=low dose, 3=high dose)"),
            ("libido", "Libido level of the person"),
        ],
    },
    "insurance": {
        "title": "Insurance Data",
        "description": ("This data set contains simulated medical costs billed by health "
                        "insurance, with various factors such as age, sex, BMI, number of "
                        "children, smoking status, and region."),
        "format": "A data frame with 1338 rows and 7 variables:",
        "source": ("Lantz, B. (2013). *Machine learning with R*. Packt. Chapter 6, file "
                   "insurance.csv, <https://github.com/dataspelunking/MLwR>. Miri Choi put a "
                   "copy on [Kaggle](https://www.kaggle.com/datasets/mirichoi0218/insurance), "
                   "and rwf downloaded it from Corey Bryant's [Data-sets repository]"
                   "(https://github.com/Corey-Bryant/Data-sets) "
                   "(researchpy). License: none stated by the author (Kaggle shows ODbL, set "
                   "by the uploader)."),
        "columns": [
            ("age", "Age of the individual"),
            ("sex", "Sex of the individual (e.g., male, female)"),
            ("bmi", "Body Mass Index of the individual"),
            ("children", "Number of children covered by the insurance"),
            ("smoker", "Smoking status (yes or no)"),
            ("region",
             "Region where the individual resides (e.g., southwest, southeast, northwest, "
             "northeast)"),
            ("charges", "Individual medical costs billed by health insurance"),
        ],
    },
    "ocean": {
        "title": "Big Five Personality Test Dataset",
        "description": ("This dataset contains responses to an interactive online Big Five "
                        "personality test conducted around 2012. Participants rated themselves "
                        "on 50 personality statements, and also provided demographic and "
                        "technical metadata. Responses were collected with informed consent. "
                        "A missing answer is coded as 0 in the 50 items and in race, engnat, "
                        "gender and hand; age and country are described below."),
        "format": "A data frame with 19719 rows and 57 variables:",
        "details": ("Personality items were rated on a five-point Likert scale: 1=Disagree, "
                    "3=Neutral, 5=Agree. Missed=0.\n\n"
                    "**race** Chosen from a drop down menu. 1=Mixed Race, 2=Arctic (Siberian, "
                    "Eskimo), 3=Caucasian (European), 4=Caucasian (Indian), 5=Caucasian "
                    "(Middle East), 6=Caucasian (North African, Other), 7=Indigenous "
                    "Australian, 8=Native American, 9=North East Asian (Mongol, Tibetan, "
                    "Korean, Japanese, etc), 10=Pacific (Polynesian, Micronesian, etc), "
                    "11=South East Asian (Chinese, Thai, Malay, Filipino, etc), 12=West "
                    "African, Bushmen, Ethiopian, 13=Other (0=missed)\n\n"
                    "**age** Entered as text (individuals reporting age < 13 were not "
                    "recorded)\n\n"
                    "**engnat** Response to \"is English your native language?\". 1=Yes, 2=No "
                    "(0=missed)\n\n"
                    "**gender** Chosen from a drop down menu. 1=Male, 2=Female, 3=Other "
                    "(0=missed)\n\n"
                    "**hand** \"What hand do you use to write with?\". 1=Right, 2=Left, 3=Both "
                    "(0=missed)\n\n"
                    "On this page users were also asked to confirm that their answers were "
                    "accurate and could be used for research. Participants who did not were "
                    "not recorded. Some values were calculated from technical information.\n\n"
                    "**country** The participant's technical location. ISO country code.\n\n"
                    "**source** How the participant came to the test. Based on HTTP Referrer. "
                    "1=from another page on the test website, 2=from google, 3=from facebook, "
                    "4=from any url with \".edu\" in its domain name (e.g. xxx.edu, "
                    "xxx.edu.au), 5=other source, or HTTP Referrer not provided (the "
                    "codebook says 6, but the data use 5).\n\n"
                    "The text on the Big Five below, from \"In psychological trait theory\" "
                    "to \"through adulthood\", is from Wikipedia, *Big Five personality "
                    "traits* (CC BY-SA), "
                    "<https://en.wikipedia.org/wiki/Big_Five_personality_traits>, as quoted on "
                    "the Kaggle page of the data.\n\n"
                    "In psychological trait theory, the Big Five personality traits, also "
                    "known as the five-factor model (FFM) and the OCEAN model, is a suggested "
                    "taxonomy, or grouping, for personality traits, developed from the 1980s "
                    "onwards. When factor analysis (a statistical technique) is applied to "
                    "personality survey data, some words used to describe aspects of "
                    "personality are often applied to the same person. For example, someone "
                    "described as conscientious is more likely to be described as \"always "
                    "prepared\" rather than \"messy\". This theory is based therefore on "
                    "semantic associations between words and not on neuropsychological "
                    "experiments. This theory uses descriptors of common language and suggests "
                    "five broad dimensions commonly used to describe the human personality and "
                    "psyche.\n\n"
                    "The theory identifies five factors:\n\n"
                    "- **Openness to experience (O)** (inventive / curious vs. consistent / "
                    "cautious)\n"
                    "- **Conscientiousness (C)** (efficient / organized vs. extravagant / "
                    "careless)\n"
                    "- **Extraversion (E)** (outgoing / energetic vs. solitary / reserved)\n"
                    "- **Agreeableness (A)** (friendly / compassionate vs. challenging / "
                    "callous)\n"
                    "- **Neuroticism (N)** (sensitive / nervous vs. resilient / confident)\n\n"
                    "The five factors are represented using the acronyms OCEAN or CANOE. "
                    "Beneath each proposed global factor, there are a number of correlated and "
                    "more specific primary factors. For example, extroversion is typically "
                    "associated with qualities such as gregariousness, assertiveness, "
                    "excitement-seeking, warmth, activity, and positive emotions. Family life "
                    "and the way someone was raised will affect these traits. Twin studies and "
                    "other research have shown that about half of the variation between "
                    "individuals results from their genetics and half from their environments. "
                    "Researchers have found conscientiousness, extroversion, openness to "
                    "experience, and neuroticism to be relatively stable from childhood "
                    "through adulthood.\n\n"
                    "Items are grouped by Big Five traits:\n\n"
                    "- **Extraversion (E)**: E1 to E10\n"
                    "- **Neuroticism (N)**: N1 to N10\n"
                    "- **Agreeableness (A)**: A1 to A10\n"
                    "- **Conscientiousness (C)**: C1 to C10\n"
                    "- **Openness (O)**: O1 to O10\n\n"
                    "Negatively keyed items are: E2, E4, E6, E8, E10, N2, N4, A1, A3, A5, A7, "
                    "C2, C4, C6, C8, O2, O4, O6. These should be reverse-coded prior to "
                    "scoring."),
        "source": ("Collected via an online personality test with informed consent (~2012). "
                   "Open-Source Psychometrics Project, Answers to the Big Five Personality "
                   "Test, constructed with items from the International Personality Item Pool "
                   "(updated 2014), <https://openpsychometrics.org/_rawdata/>, file BIG5.zip "
                   "with the data and the codebook. rwf's copy comes from the copy of Lucas "
                   "Greenwell on [Kaggle](https://www.kaggle.com/datasets/lucasgreenwell/"
                   "ocean-five-factor-personality-test-responses). License: none stated by "
                   "openpsychometrics.org (Kaggle shows ODbL, set by the uploader). The items "
                   "are the IPIP Big-Five Factor Markers (Goldberg, 1992), which are in the "
                   "public domain: <https://ipip.ori.org/>."),
        "columns": [
            ("race", "Race / ethnic background (1–13, 0=missing)"),
            ("age",
             "Age (integer, entered as text; participants under 13 were not recorded). 83 "
             "values over 100 are not ages: 73 are birth years (1961-2000), and 10 are errors "
             "(118 to 999999999)"),
            ("engnat", "Is English your native language? (1=Yes, 2=No, 0=missing)"),
            ("gender", "1=Male, 2=Female, 3=Other, 0=missing"),
            ("hand", "Dominant writing hand: 1=Right, 2=Left, 3=Both, 0=missing"),
            ("source",
             "How participant came to the test site: 1=Internal link, 2=Google, 3=Facebook, "
             "4=.edu site, 5=Other / unknown (the codebook says 6, but the data use 5)"),
            ("country",
             "Two-letter ISO country code (e.g., \"US\", \"GB\"). \"(nu\" (369 rows, a cut "
             "\"(null)\") and \"\" (1 row) mark an unknown location. The 8 NA are Namibia, "
             "whose code \"NA\" read.csv() reads as missing"),
            ("E1", "I am the life of the party."),
            ("E2", "I don't talk a lot."),
            ("E3", "I feel comfortable around people."),
            ("E4", "I keep in the background."),
            ("E5", "I start conversations."),
            ("E6", "I have little to say."),
            ("E7", "I talk to a lot of different people at parties."),
            ("E8", "I don't like to draw attention to myself."),
            ("E9", "I don't mind being the center of attention."),
            ("E10", "I am quiet around strangers."),
            ("N1", "I get stressed out easily."),
            ("N2", "I am relaxed most of the time."),
            ("N3", "I worry about things."),
            ("N4", "I seldom feel blue."),
            ("N5", "I am easily disturbed."),
            ("N6", "I get upset easily."),
            ("N7", "I change my mood a lot."),
            ("N8", "I have frequent mood swings."),
            ("N9", "I get irritated easily."),
            ("N10", "I often feel blue."),
            ("A1", "I feel little concern for others."),
            ("A2", "I am interested in people."),
            ("A3", "I insult people."),
            ("A4", "I sympathize with others' feelings."),
            ("A5", "I am not interested in other people's problems."),
            ("A6", "I have a soft heart."),
            ("A7", "I am not really interested in others."),
            ("A8", "I take time out for others."),
            ("A9", "I feel others' emotions."),
            ("A10", "I make people feel at ease."),
            ("C1", "I am always prepared."),
            ("C2", "I leave my belongings around."),
            ("C3", "I pay attention to details."),
            ("C4", "I make a mess of things."),
            ("C5", "I get chores done right away."),
            ("C6", "I often forget to put things back in their proper place."),
            ("C7", "I like order."),
            ("C8", "I shirk my duties."),
            ("C9", "I follow a schedule."),
            ("C10", "I am exacting in my work."),
            ("O1", "I have a rich vocabulary."),
            ("O2", "I have difficulty understanding abstract ideas."),
            ("O3", "I have a vivid imagination."),
            ("O4", "I am not interested in abstract ideas."),
            ("O5", "I have excellent ideas."),
            ("O6", "I do not have a good imagination."),
            ("O7", "I am quick to understand things."),
            ("O8", "I use difficult words."),
            ("O9", "I spend time reflecting on things."),
            ("O10", "I am full of ideas."),
        ],
    },
    "personality": {
        "title": "Big Five Inventory (BFI-44) Personality Dataset",
        "description": ("Responses from 433 participants to the Big Five Inventory (BFI-44), a "
                        "widely used measure of the five major dimensions of personality: "
                        "Extraversion (E), Agreeableness (A), Conscientiousness (C), "
                        "Neuroticism (N), and Openness to Experience (O). Items are rated on a "
                        "1-5 Likert scale; pers03 holds one 6, outside the scale. "
                        "Reverse-scored items are marked with (R): reverse them with 6 - x."),
        "format": ("A data frame with 433 rows and 44 variables (the complete cases of 459 "
                   "respondents):"),
        "source": ("Ken Butler, data file personality.txt of his course book Problems and "
                   "Solutions in Applied Statistics (University of Toronto Scarborough), "
                   "<https://ritsokiguess.site/datafiles/personality.txt>, "
                   "<https://nxskok.github.io/pasias/>. rwf's copy keeps its 433 complete "
                   "cases, without the id column and with the names in lowercase. The study "
                   "that collected the data is unknown. License: none stated. The text of the "
                   "BFI items is copyright 1991 by Oliver P. John, free for non-commercial "
                   "research use."),
        "references": ("John, O. P., & Srivastava, S. (1999). The Big Five trait taxonomy: "
                       "History, measurement, and theoretical perspectives. In L. A. Pervin & "
                       "O. P. John (Eds.), *Handbook of personality: Theory and research* (2nd "
                       "ed., pp. 102-138). Guilford Press.\n\n"
                       "John, O. P., Donahue, E. M., & Kentle, R. L. (1991). *The Big Five "
                       "Inventory: Versions 4a and 54*. University of California, Berkeley, "
                       "Institute of Personality and Social Research."),
        "columns": [
            ("pers01", "[E] Is talkative"),
            ("pers02", "[A-R] Tends to find fault with others"),
            ("pers03", "[C] Does a thorough job"),
            ("pers04", "[N] Is depressed, blue"),
            ("pers05", "[O] Is original, comes up with new ideas"),
            ("pers06", "[E-R] Is reserved"),
            ("pers07", "[A] Is helpful and unselfish with others"),
            ("pers08", "[C-R] Can be somewhat careless"),
            ("pers09", "[N-R] Is relaxed, handles stress well"),
            ("pers10", "[O] Is curious about many different things"),
            ("pers11", "[E] Is full of energy"),
            ("pers12", "[A-R] Starts quarrels with others"),
            ("pers13", "[C] Is a reliable worker"),
            ("pers14", "[N] Can be tense"),
            ("pers15", "[O] Is ingenious, a deep thinker"),
            ("pers16", "[E] Generates a lot of enthusiasm"),
            ("pers17", "[A] Has a forgiving nature"),
            ("pers18", "[C-R] Tends to be disorganized"),
            ("pers19", "[N] Worries a lot"),
            ("pers20", "[O] Has an active imagination"),
            ("pers21", "[E-R] Tends to be quiet"),
            ("pers22", "[A] Is generally trusting"),
            ("pers23", "[C-R] Tends to be lazy"),
            ("pers24", "[N-R] Is emotionally stable, not easily upset"),
            ("pers25", "[O] Is inventive"),
            ("pers26", "[E] Has an assertive personality"),
            ("pers27", "[A-R] Can be cold and aloof"),
            ("pers28", "[C] Perseveres until the task is finished"),
            ("pers29", "[N] Can be moody"),
            ("pers30", "[O] Values artistic, aesthetic experiences"),
            ("pers31", "[E-R] Is sometimes shy, inhibited"),
            ("pers32", "[A] Is considerate and kind to almost everyone"),
            ("pers33", "[C] Does things efficiently"),
            ("pers34", "[N-R] Remains calm in tense situations"),
            ("pers35", "[O-R] Prefers work that is routine"),
            ("pers36", "[E] Is outgoing, sociable"),
            ("pers37", "[A-R] Is sometimes rude to others"),
            ("pers38", "[C] Makes plans and follows through with them"),
            ("pers39", "[N] Gets nervous easily"),
            ("pers40", "[O] Likes to reflect, play with ideas"),
            ("pers41", "[O-R] Has few artistic interests"),
            ("pers42", "[A] Likes to cooperate with others"),
            ("pers43", "[C-R] Is easily distracted"),
            ("pers44", "[O] Is sophisticated in art, music, or literature"),
        ],
    },
    "responses": {
        "title": "Young People Survey Responses",
        "description": ("Survey responses from 1010 young people (15-30 years old) on music "
                        "preferences, movie preferences, hobbies, phobias, health habits, "
                        "personality traits, spending habits, and demographics."),
        "format": ("A data frame with 1010 rows and 151 variables. Most items are rated from 1 "
                   "to 5: the music and movie genres (Dance to Opera, Horror to Action) from 1 "
                   "(don't enjoy at all) to 5 (enjoy very much); the hobbies and interests "
                   "(History to Pets) from 1 (not interested) to 5 (very interested); the "
                   "phobias (Flying to Fear of public speaking) from 1 (not afraid at all) to 5 "
                   "(very afraid of); Slow songs or fast songs from 1 (slow paced music) to 5 "
                   "(fast paced music); and Music, Movies and the items from Healthy eating to "
                   "Spending on healthy eating from 1 (strongly disagree) to 5 (strongly "
                   "agree). Eleven columns hold text answers (listed with their values below); "
                   "in these an empty string (\"\") marks a missing answer. The numeric "
                   "columns use NA for a missing answer."),
        "source": ("Sabo, M. (2016). Young People Survey [Data set]. Kaggle. "
                   "<https://www.kaggle.com/datasets/miroslavsabo/young-people-survey>. In "
                   "2013, students of Statistics at FSEV UK (Comenius University in "
                   "Bratislava) asked their friends, Slovaks aged 15-30, to take part; the "
                   "questionnaire was in Slovak and was later translated into English. "
                   "License: CC0 1.0. rwf downloaded it from Corey Bryant's "
                   "[Data-sets repository]"
                   "(https://github.com/Corey-Bryant/Data-sets) (researchpy), which added "
                   "Participant Number."),
        "columns": [
            ("Participant Number",
             "Unique participant identifier: the row number, added by researchpy (not in the "
             "original data)"),
            ("Music", "Interest in music generally"),
            ("Slow songs or fast songs", "Preference for slow vs fast songs"),
            ("Dance", "Interest in dance music"),
            ("Folk", "Interest in folk music"),
            ("Country", "Interest in country music"),
            ("Classical music", "Interest in classical music"),
            ("Musical", "Interest in musicals"),
            ("Pop", "Interest in pop music"),
            ("Rock", "Interest in rock music"),
            ("Metal or Hardrock", "Interest in metal / hardrock"),
            ("Punk", "Interest in punk music"),
            ("Hiphop, Rap", "Interest in hiphop / rap"),
            ("Reggae, Ska", "Interest in reggae / ska"),
            ("Swing, Jazz", "Interest in swing / jazz"),
            ("Rock n roll", "Interest in rock n roll"),
            ("Alternative", "Interest in alternative music"),
            ("Latino", "Interest in Latino music"),
            ("Techno, Trance", "Interest in techno / trance"),
            ("Opera", "Interest in opera"),
            ("Movies", "Interest in movies generally"),
            ("Horror", "Interest in horror films"),
            ("Thriller", "Interest in thrillers"),
            ("Comedy", "Interest in comedy films"),
            ("Romantic", "Interest in romantic films"),
            ("Sci-fi", "Interest in sci-fi films"),
            ("War", "Interest in war films"),
            ("Fantasy/Fairy tales", "Interest in fantasy films"),
            ("Animated", "Interest in animated films"),
            ("Documentary", "Interest in documentaries"),
            ("Western", "Interest in westerns"),
            ("Action", "Interest in action films"),
            ("History", "Interest in history"),
            ("Psychology", "Interest in psychology"),
            ("Politics", "Interest in politics"),
            ("Mathematics", "Interest in mathematics"),
            ("Physics", "Interest in physics"),
            ("Internet", "Interest in internet"),
            ("PC", "Interest in computers"),
            ("Economy Management", "Interest in economy / management"),
            ("Biology", "Interest in biology"),
            ("Chemistry", "Interest in chemistry"),
            ("Reading", "Interest in poetry reading"),
            ("Geography", "Interest in geography"),
            ("Foreign languages", "Interest in foreign languages"),
            ("Medicine", "Interest in medicine"),
            ("Law", "Interest in law"),
            ("Cars", "Interest in cars"),
            ("Art exhibitions", "Interest in art"),
            ("Religion", "Interest in religion"),
            ("Countryside, outdoors", "Interest in countryside / outdoors"),
            ("Dancing", "Interest in dancing"),
            ("Musical instruments", "Interest in playing musical instruments"),
            ("Writing", "Interest in poetry writing"),
            ("Passive sport", "Interest in sport and leisure activities"),
            ("Active sport", "Interest in sport at competitive level"),
            ("Gardening", "Interest in gardening"),
            ("Celebrities", "Interest in celebrities"),
            ("Shopping", "Interest in shopping"),
            ("Science and technology", "Interest in science and technology"),
            ("Theatre", "Interest in theater"),
            ("Fun with friends", "Enjoyment of socializing with friends"),
            ("Adrenaline sports", "Interest in adrenaline sports"),
            ("Pets", "Interest in pets"),
            ("Flying", "Fear of flying"),
            ("Storm", "Fear of storms"),
            ("Darkness", "Fear of darkness"),
            ("Heights", "Fear of heights"),
            ("Spiders", "Fear of spiders"),
            ("Snakes", "Fear of snakes"),
            ("Rats", "Fear of rats"),
            ("Ageing", "Fear of aging"),
            ("Dangerous dogs", "Fear of dangerous dogs"),
            ("Fear of public speaking", "Fear of public speaking"),
            ("Smoking",
             "Smoking habits (text: \"never smoked\", \"tried smoking\", \"former smoker\", "
             "\"current smoker\")"),
            ("Alcohol",
             "Alcohol consumption (text: \"never\", \"social drinker\", \"drink a lot\")"),
            ("Healthy eating", "\"I live a very healthy lifestyle.\""),
            ("Daily events", "\"I take notice of what goes on around me.\""),
            ("Prioritising workload",
             "\"I try to do tasks as soon as possible and not leave them until last minute.\""),
            ("Writing notes", "Habit of writing notes"),
            ("Workaholism", "Tendency toward workaholism"),
            ("Thinking ahead", "Tendency to think ahead"),
            ("Final judgement",
             "\"I believe that bad people will suffer one day and good people will be "
             "rewarded.\""),
            ("Reliability", "Self-rated reliability"),
            ("Keeping promises", "Tendency to keep promises"),
            ("Loss of interest",
             "\"I can fall for someone very quickly and then completely lose interest.\""),
            ("Friends versus money", "Attitude toward friends vs money"),
            ("Funniness", "\"I always try to be the funniest one.\""),
            ("Fake", "Tendency to be fake"),
            ("Criminal damage", "\"I damaged things in the past when angry.\""),
            ("Decision making", "Decision-making style"),
            ("Elections", "Attitude toward elections"),
            ("Self-criticism", "Tendency toward self-criticism"),
            ("Judgment calls", "\"I can tell if people listen to me or not when I talk to them.\""),
            ("Hypochondria", "Tendency toward hypochondria"),
            ("Empathy", "Level of empathy"),
            ("Eating to survive", "Attitude toward eating"),
            ("Giving", "Tendency to give to others"),
            ("Compassion to animals", "Compassion toward animals"),
            ("Borrowed stuff", "\"I look after things I have borrowed from others.\""),
            ("Loneliness", "Tendency to feel lonely"),
            ("Cheating in school", "\"I used to cheat at school.\""),
            ("Health", "\"I worry about my health.\""),
            ("Changing the past", "Desire to change the past"),
            ("God", "Belief in God"),
            ("Dreams", "\"I always have good dreams.\""),
            ("Charity", "Attitude toward charity"),
            ("Number of friends", "\"I have lots of friends.\""),
            ("Punctuality",
             "Self-rated punctuality (text: \"i am often early\", \"i am always on time\", \"i "
             "am often running late\")"),
            ("Lying",
             "Tendency to lie (text: \"never\", \"sometimes\", \"only to avoid hurting "
             "someone\", \"everytime it suits me\")"),
            ("Waiting", "Attitude toward waiting"),
            ("New environment", "Comfort in new environments"),
            ("Mood swings", "Tendency to have mood swings"),
            ("Appearence and gestures", "Attention to appearance and gestures"),
            ("Socializing", "Enjoyment of socializing"),
            ("Achievements", "\"I always let other people know about my achievements.\""),
            ("Responding to a serious letter",
             "\"I think carefully before answering any important letters.\""),
            ("Children", "Attitude toward children"),
            ("Assertiveness", "Level of assertiveness"),
            ("Getting angry", "Tendency to get angry"),
            ("Knowing the right people", "Value placed on knowing the right people"),
            ("Public speaking", "\"I have to be well prepared before public speaking.\""),
            ("Unpopularity", "Attitude toward unpopularity"),
            ("Life struggles", "\"I cry when I feel down or things don't go the right way.\""),
            ("Happiness in life", "Self-rated happiness"),
            ("Energy levels", "Self-rated energy levels"),
            ("Small - big dogs", "\"I prefer big dangerous dogs to smaller, calmer dogs.\""),
            ("Personality", "\"I believe all my personality traits are positive.\""),
            ("Finding lost valuables", "Tendency to return lost valuables"),
            ("Getting up", "\"I find it very difficult to get up in the morning.\""),
            ("Interests or hobbies", "\"I have many different hobbies and interests.\""),
            ("Parents' advice", "Attitude toward parents' advice"),
            ("Questionnaires or polls", "Attitude toward questionnaires"),
            ("Internet usage",
             "Time spent on the internet (text: \"no time at all\", \"less than an hour a "
             "day\", \"few hours a day\", \"most of the day\")"),
            ("Finances", "\"I save all the money I can.\""),
            ("Shopping centres", "Attitude toward shopping centers"),
            ("Branded clothing", "Attitude toward branded clothing"),
            ("Entertainment spending", "Spending on entertainment"),
            ("Spending on looks", "Spending on looks"),
            ("Spending on gadgets", "Spending on gadgets"),
            ("Spending on healthy eating", "Spending on healthy eating"),
            ("Age", "Age in years"),
            ("Height",
             "Height in cm (one value of 62, also in the original data, looks like an error)"),
            ("Weight", "Weight in kg"),
            ("Number of siblings", "Number of siblings"),
            ("Gender", "text: \"female\", \"male\""),
            ("Left - right handed", "text: \"right handed\", \"left handed\""),
            ("Education",
             "text: \"currently a primary school pupil\", \"primary school\", \"secondary "
             "school\", \"college/bachelor degree\", \"masters degree\", \"doctorate degree\""),
            ("Only child", "text: \"yes\", \"no\""),
            ("Village - town", "text: \"village\", \"city\""),
            ("House - block of flats", "text: \"house/bungalow\", \"block of flats\""),
        ],
    },
    "responses_state": {
        "title": "Responses State Data",
        "description": ("This data set contains simulated state information paired with "
                        "participant numbers from the responses data set."),
        "format": "A data frame with 1010 rows and 2 variables:",
        "source": ("Simulated data (not real), made by Corey Bryant, the author of researchpy, "
                   "to pair with the responses data in examples of merging, in his Data-sets "
                   "repository, <https://github.com/Corey-Bryant/Data-sets>. License: none "
                   "stated."),
        "columns": [
            ("Participant Number", "Unique identifier for each participant"),
            ("State", "State code where the participant resides (e.g., MI, OH, CO, CA, MA, WA)"),
        ],
    },
    "sexual_comp": {
        "title": "Sexual Compulsivity Scale Data",
        "description": ("Responses from 3,376 participants to the Sexual Compulsivity Scale of "
                        "Kalichman and Rompa (1995), a 10-item questionnaire, in its online "
                        "version on openpsychometrics.org. Only the takers who said their "
                        "answers were accurate and could be used for research were kept "
                        "(79%). The wording of the items is in the codebook of the original "
                        "data (see Source)."),
        "format": ("A data frame with 3376 rows and 13 variables. Q1-Q10 are rated from 1 (not "
                   "at all like me) to 4 (very much like me). The codebook has no 0, but the "
                   "data have 195 zeros (in 133 rows), most likely unanswered items. `score` "
                   "is the sum of Q1-Q10, zeros included (10-40 when all ten items are "
                   "answered). Age was entered as text, and ages under 14 were removed; 999, "
                   "123 and 100 are not plausible ages."),
        "source": ("Open-Source Psychometrics Project, Answers to the Sexual Compulsivity "
                   "Scale (updated 2012), <https://openpsychometrics.org/_rawdata/>, file "
                   "SCS.zip with the data and the codebook. rwf downloaded it from Corey "
                   "Bryant's [Data-sets repository]"
                   "(https://github.com/Corey-Bryant/Data-sets) (researchpy). License: "
                   "none stated."),
        "references": ("Kalichman, S. C., & Rompa, D. (1995). Sexual sensation seeking and "
                       "Sexual Compulsivity Scales: Validity, and predicting HIV risk "
                       "behavior. *Journal of Personality Assessment*, 65(3), 586-601. "
                       "<https://doi.org/10.1207/s15327752jpa6503_16>"),
        "columns": [
            ("Q1", "Sexual compulsivity item 1 (1-4; 0 most likely not answered)"),
            ("Q2", "Sexual compulsivity item 2 (1-4; 0 most likely not answered)"),
            ("Q3", "Sexual compulsivity item 3 (1-4; 0 most likely not answered)"),
            ("Q4", "Sexual compulsivity item 4 (1-4; 0 most likely not answered)"),
            ("Q5", "Sexual compulsivity item 5 (1-4; 0 most likely not answered)"),
            ("Q6", "Sexual compulsivity item 6 (1-4; 0 most likely not answered)"),
            ("Q7", "Sexual compulsivity item 7 (1-4; 0 most likely not answered)"),
            ("Q8", "Sexual compulsivity item 8 (1-4; 0 most likely not answered)"),
            ("Q9", "Sexual compulsivity item 9 (1-4; 0 most likely not answered)"),
            ("Q10", "Sexual compulsivity item 10 (1-4; 0 most likely not answered)"),
            ("score", "Total scale score (sum of Q1-Q10)"),
            ("gender", "Gender (1=Male, 2=Female, 3=Other, 0=Not answered)"),
            ("age", "Age in years (999, 123 and 100 are not plausible)"),
        ],
    },
    "titanic": {
        "title": "Titanic Dataset",
        "description": ("A dataset containing information about passengers on the Titanic: the "
                        "titanic3 data of the Vanderbilt University Department of "
                        "Biostatistics, with 1309 passengers and no crew."),
        "format": ("A data frame with 1309 rows and 15 variables. An empty string (\"\") marks "
                   "a missing value in cabin (1014 rows), embarked (2), boat (823) and "
                   "home.dest (564), and NA in age (263), fare (1) and body (1188)."),
        "source": ("titanic3 (file titanic3.xls), made by Thomas E. Cason (University of "
                   "Virginia) from Encyclopedia Titanica, "
                   "<https://hbiostat.org/data/repo/titanic.html>. \"Data obtained from "
                   "<http://hbiostat.org/data> courtesy of the Vanderbilt University "
                   "Department of Biostatistics.\" rwf added PassengerId and put survived "
                   "before pclass. License: none named; the site gives \"permission ... to "
                   "anyone wishing to use the data sets\"."),
        "references": ("Eaton, J. P., & Haas, C. A. (1994). *Titanic: Triumph and tragedy*. "
                       "Patrick Stephens. Its passenger list was edited by Michael A. "
                       "Findlay.\n\n"
                       "Simonoff, J. S. (1997). The \"unusual episode\" and a second "
                       "statistics course. *Journal of Statistics Education*, 5(1)."),
        "columns": [
            ("PassengerId", "Unique identifier for each passenger: the row number, added by rwf"),
            ("survived", "Survival status (0=No, 1=Yes)"),
            ("pclass", "Passenger class (1=1st, 2=2nd, 3=3rd)"),
            ("name", "Name of the passenger"),
            ("sex", "Gender of the passenger"),
            ("age", "Age of the passenger in years (fractional below 1; xx.5 when estimated)"),
            ("sibsp", "Number of siblings / spouses aboard the Titanic"),
            ("parch", "Number of parents / children aboard the Titanic"),
            ("ticket", "Ticket number"),
            ("fare", "Passenger fare in pre-1970 British pounds"),
            ("cabin", "Cabin number"),
            ("embarked", "Port of embarkation (C=Cherbourg; Q=Queenstown; S=Southampton)"),
            ("boat", "Lifeboat number or letter"),
            ("body", "Body identification number of a victim whose body was recovered"),
            ("home.dest", "Home destination"),
        ],
    },
    # pwf's extra example data, documented as in R's help pages (?datasets::infert, ?datasets::iris,
    # ?thurstonianIRT::triplets)
    "infert": {
        "package": "datasets::infert",
        "title": "Infertility after Spontaneous and Induced Abortion",
        "description": ("This is a matched case-control study dating from before the availability "
                        "of conditional logistic regression."),
        "format": "A data frame with 248 rows and 8 variables:",
        "note": ("One case with two prior spontaneous abortions and two prior induced "
                 "abortions is omitted."),
        "source": ("Trichopoulos D, Handanos N, Danezis J, Kalandidi A, Kalapothaki V (1976). "
                   "“Induced Abortion and Secondary Infertility.” *BJOG: An International "
                   "Journal of Obstetrics & Gynaecology*, **83**(8), 645-650. "
                   "doi:10.1111/j.1471-0528.1976.tb00904.x "
                   "<https://doi.org/10.1111/j.1471-0528.1976.tb00904.x>. License: GPL-2 | "
                   "GPL-3 (part of R)."),
        "columns": [
            ("education", "0 = 0-5 years, 1 = 6-11 years, 2 = 12+ years"),
            ("age", "age in years of case"),
            ("parity", "count"),
            ("induced", "number of prior induced abortions: 0 = 0, 1 = 1, 2 = 2 or more"),
            ("case", "case status: 1 = case, 0 = control"),
            ("spontaneous", "number of prior spontaneous abortions: 0 = 0, 1 = 1, 2 = 2 or more"),
            ("stratum", "matched set number: 1-83"),
            ("pooled.stratum", "stratum number: 1-63"),
        ],
    },
    "iris": {
        "package": "datasets::iris",
        "title": "Edgar Anderson's Iris Data",
        "description": ("This famous (Fisher's or Anderson's) iris data set gives the "
                        "measurements in centimeters of the variables sepal length and width and "
                        "petal length and width, respectively, for 50 flowers from each of 3 "
                        "species of iris. The species are *Iris setosa*, *versicolor*, and "
                        "*virginica*."),
        "format": ("`iris` is a data frame with 150 cases (rows) and 5 variables (columns) "
                   "named `Sepal.Length`, `Sepal.Width`, `Petal.Length`, `Petal.Width`, and "
                   "`Species`."),
        "source": ("Fisher (1936).\n\nThe data were collected by Anderson (1935). License: "
                   "GPL-2 | GPL-3 (part of R)."),
        "references": ("Anderson E (1935). “The Irises of the Gaspe Peninsula.” *Bulletin of the "
                       "American Iris Society*, **59**, 2-5.\n\n"
                       "Becker RA, Chambers JM, Wilks AR (1988). *The New S Language*. Chapman "
                       "and Hall/CRC, London. ISBN 053409192X.\n\n"
                       "Fisher RA (1936). “The Use of Multiple Measurements in Taxonomic "
                       "Problems.” *Annals of Eugenics*, **7**(2), 179-188. "
                       "doi:10.1111/j.1469-1809.1936.tb02137.x "
                       "<https://doi.org/10.1111/j.1469-1809.1936.tb02137.x>."),
        "columns": [],
    },
    "tirt_triplets": {
        "package": "thurstonianIRT::triplets",
        "title": "Triplets of Pairwise Comparisons",
        "description": ("This data set contains synthetic data of the first 200 out of a total of "
                        "2000 participants on 4 triplets, originally generated as part of Brown "
                        "and Maydeu-Olivares (2012). In each triplet, participants had to rank "
                        "the three alternative items according to their preference. Responses "
                        "were then converted into a set of dichotomous pairwise responses "
                        "between all the three alternatives. More details can be found in Brown "
                        "and Maydeu-Olivares (2012)."),
        "format": ("A data frame of 200 observations containing information on 12 variables. "
                   "Overall, the 12 items measure 3 different traits. Items 1, 4, 7, and 10 "
                   "load on trait 1, items 2, 5, 8, and 11 load on trait 2, and items 3, 6, 9, "
                   "and 12 load on trait 3. Moreover, items 4, 9, and 11 are inverted."),
        "source": ("Brown, A. & Maydeu-Olivares, A. (2012). Fitting a Thurstonian IRT model to "
                   "forced-choice data using Mplus. Behavior Research Methods, 44, 1135–1147. "
                   "DOI: 10.3758/s13428-012-0217-x. License: GPL (>= 3) (thurstonianIRT)."),
        "columns": [(f"i{a}i{b}", f"Response preferences between item {a} and {b}.")
                    for a, b in [(1, 2), (1, 3), (2, 3), (4, 5), (4, 6), (5, 6), (7, 8), (7, 9),
                                 (8, 9), (10, 11), (10, 12), (11, 12)]],
    },
}


def _data_dir():
    """The data folder: inside the installed package, or the repository's data/ next to the sources."""
    try:
        packaged = resources.files(__package__ or "pwf") / "data"
        if packaged.is_dir():
            return Path(str(packaged))
    except (ModuleNotFoundError, TypeError):
        pass
    here = Path(__file__).resolve().parent
    for candidate in (here / "data", here.parent / "data", here.parent.parent / "data"):
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError("pwf's data folder was not found")


def _r_read_csv(path, sep=","):
    """utils::read.csv: "NA" is missing, empty text stays "", columns of numbers (and blanks) are numeric."""
    frame = pd.read_csv(path, sep=sep, keep_default_na=False, na_values=["NA"])
    for column in frame.columns:
        if frame[column].dtype == object or pd.api.types.is_string_dtype(frame[column]):
            values = frame[column].replace("", pd.NA)
            numbers = pd.to_numeric(values.dropna(), errors="coerce")
            if numbers.notna().all() and len(numbers):
                frame[column] = pd.to_numeric(values, errors="coerce")
    return frame


def load_dataset(name):
    """
    One of rwf's datasets (or pwf's extra example data) as a DataFrame.

    Parameters:
    name (str): Dataset name with or without rwf's "df_" prefix: admission,
        automotive_data, blood_pressure, co2, crop_yield, difficile,
        insurance, ocean, personality, responses, responses_state,
        sexual_comp, titanic; or infert, iris, tirt_triplets.

    Returns:
    pandas.DataFrame: The data.

    Examples:
    >>> df_insurance = load_dataset("df_insurance")
    >>> df_ocean = load_dataset("ocean")
    """
    key = name[3:] if name.startswith("df_") else name
    if key not in DATASETS + EXTRA_DATASETS:
        raise ValueError(f"unknown dataset {name!r}; available: {', '.join(DATASETS + EXTRA_DATASETS)}")
    frame = _r_read_csv(_data_dir() / f"{key}.csv", sep="\t" if key == "ocean" else ",")
    if key == "infert":  # R's factor keeps its levels in this order, not the alphabetical one
        frame["education"] = pd.Categorical(frame["education"],
                                            categories=["0-5yrs", "6-11yrs", "12+ yrs"])
    return frame


def describe_dataset(name):
    """
    The help page of a dataset (rwf's ?df_insurance) as Markdown text: title,
    description, usage, format with a line per column, details, source and
    references.

    Parameters:
    name (str): Dataset name, with or without rwf's "df_" prefix, as in
        load_dataset().

    Returns:
    str: The documentation.

    Examples:
    >>> print(describe_dataset("admission"))
    """
    key = name[3:] if name.startswith("df_") else name
    if key not in DATASET_DOCS:
        raise ValueError(f"unknown dataset {name!r}; available: {', '.join(DATASET_DOCS)}")
    doc = DATASET_DOCS[key]
    r_name = f"df_{key}" if key in DATASETS else key
    lines = [f"# {doc['title']}", "", doc["description"], "", "## Usage", "", "```python",
             "from pwf.datasets import load_dataset", "", f'{r_name} = load_dataset("{key}")',
             "```", "", "## Format", "", doc["format"]]
    if doc["columns"]:
        lines += ["", "| Column | Description |", "| --- | --- |"]
        lines += [f"| `{column}` | {text} |" for column, text in doc["columns"]]
    for section in ("details", "note", "source", "references"):
        if doc.get(section):
            lines += ["", f"## {section.capitalize()}", "", doc[section]]
    if doc.get("package"):
        lines += ["", f"From R: `{doc['package']}`."]
    return "\n".join(lines) + "\n"


def data_path(filename):
    """
    Path of a file in pwf's data folder, e.g. data_path("tirt_lavaan_model.txt")
    (thurstonianIRT's lavaan syntax for tirt_triplets) or data_path("ocean_codebook.txt").

    Parameters:
    filename (str): File name.

    Returns:
    pathlib.Path: The path.
    """
    return _data_dir() / filename


def list_datasets():
    """Names of the available datasets (rwf's first)."""
    return DATASETS + EXTRA_DATASETS
