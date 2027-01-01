# Beyond Credit Score
### Assessing Creditworthiness Using Alternative Data and Machine Learning

## 1. Project Overview
An end-to-end machine learning pipeline that evaluates the borrower's creditworthiness using alternative data to help lenders identify creditworthy applicants who are overlooked by the traditional credit assessment. 

## 2. Problem Statement
Traditional credit assessment relies heavily on historical credit information, which may not fully reflect an individual's financial circumstances, financial behaviour, ability or propensity to repay a loan. Individuals with limited credit history, low credit scores or relatively low credit limits may face difficulties when being assessed for credit, even when they demonstrate responsible financial behaviour.

Limited credit activity does not necessarily indicate financial instability or an inability to repay debt. Similarly, a favourable credit history does not guarantee future repayment. Consequently, relying primarily on traditional credit information may result in an incomplete assessment of an individual's creditworthiness, potentially overlooking creditworthy applicants while failing to fully identify repayment risks.

## 3. Research aim
To investigate whether integrating alternative financial and behavioural data with traditional credit information can improve creditworthiness assessment and support more informed lending decisions.

## 4. Research objectives
- To investigate the limitations of relying solely on traditional credit information when assessing an individual's creditworthiness.
- To develop and compare machine learning models using traditional credit information, alternative financial and behavioural data, and a combination of both.
- To evaluate whether integrating alternative financial and behavioural data with traditional credit information improves credit risk prediction compared to relying solely on traditional credit information.
- To assess the potential of alternative financial and behavioural data, both independently and in combination with traditional credit information, to identify creditworthy applicants with limited or no credit history while maintaining acceptable levels of lending risk.

## 5. Research questions
- What are the limitations of relying solely on traditional credit information when assessing an individual's creditworthiness?
- How effective is alternative financial and behavioural data in assessing the creditworthiness of individuals in the absence of traditional credit information?
- Does integrating alternative financial and behavioural data with traditional credit information improve credit risk prediction compared to relying solely on traditional credit information?
- How does incorporating alternative financial and behavioural data affect credit approval rates and default risk among applicants with limited or no credit history?

## 6. Dataset description
### 6.1 Dataset overview
This project uses the Home Credit Default Risk dataset, which contains financial, demographic, historical credit and repayment information about loan applicants. The dataset provides a basis for investigating the effectiveness of different sources of information in assessing creditworthiness and predicting credit risk.

### 6.2 Dataset selection 
The following datasets have been selected based on their relevance to the research objectives:
- "application_train.csv": Contains applicant-level information, including income, employment status, household characteristics, loan application details and the target variable. It serves as the primary dataset for assessing applicants' financial circumstances and predicting repayment difficulties.
- "bureau.csv": Contains historical credit information reported by other financial institutions, including existing and previous credit obligations, outstanding balances and overdue payments. It provides a basis for assessing applicants using traditional credit information.
- "installments_payments.csv": Contains historical loan repayment records, including scheduled payment amounts, actual payment amounts and payment dates. It provides supplementary behavioural information for assessing repayment consistency and historical payment performanc

### 6.3 Dataset limitations
Although the selected datasets contain various financial and behavioural indicators, they do not provide everyday financial transaction records, such as rental payments, utility payments, insurance payments and general spending patterns. Access to detailed personal financial information is often restricted due to privacy, confidentiality and data protection requirements, including those established under the Protection of Personal Information Act (POPIA) in South Africa.

Consequently, this project utilises the available non-credit financial indicators and supplementary credit-related behavioural information to assess creditworthiness. However, historical loan repayments remain credit-related information and cannot be used as an independent source of alternative data for individuals without credit history. These limitations may affect the comprehensiveness of the creditworthiness assessment and the extent to which the research findings can be generalised to individuals with limited or no credit history.

Dataset source: https://www.kaggle.com/competitions/home-credit-default-risk/data

## 7. Methodology
