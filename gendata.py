import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os

# Create a Faker instance for generating realistic data
fake = Faker()

def generate_fake_news_samples(num_samples=50):
    """Generate fake news samples with common manipulation patterns"""
    samples = []
    
    fake_news_templates = [
        # Health/Medical fake news
        {
            'title': "SHOCKING: {fruit} Juice CURES {disease} in 24 Hours! Doctors AMAZED!",
            'text': "BREAKING: A secret remedy using {fruit} juice has been discovered to completely cure {disease}. Big Pharma is trying to SUPPRESS this information! Dr. {name}, who wishes to remain anonymous, confirms that drinking 3 glasses daily eliminates symptoms. Experts are FURIOUS at this breakthrough! SHARE this before it gets DELETED!"
        },
        {
            'title': "{product} DESTROYS {disease} Cells - {company} HIDING the TRUTH!",
            'text': "You won't believe what {company} has been hiding! {product}, a common household item, has been proven to DESTROY {disease} cells. Clinical trials show 99% effectiveness, but the government is covering it up. Sources say this could END the pharmaceutical industry. URGENT: Share this life-saving information!"
        },
        
        # Conspiracy fake news
        {
            'title': "Government ADMITS {event} Was STAGED - Whistleblower LEAKS Documents",
            'text': "A high-level government insider has leaked documents proving {event} was completely fabricated. The documents, obtained by anonymous sources, reveal a massive conspiracy involving {group}. Officials are in PANIC mode trying to contain the story. This EXPLOSIVE revelation changes everything!"
        },
        {
            'title': "{celebrity} Found ALIVE! {years} Years After Supposed Death - PHOTO Evidence",
            'text': "EXCLUSIVE: {celebrity}, who was officially declared dead {years} years ago, has been spotted in {location}. Photos obtained show the star looking younger than ever. Friends say it was all a cover-up. The TRUTH is finally coming out! WARNING: They don't want you to see this!"
        },
        
        # Financial fake news
        {
            'title': "{currency} to COLLAPSE NEXT WEEK - Insider Warns of ECONOMIC MELTDOWN",
            'text': "A financial insider has leaked information that {currency} will become WORTHLESS within days. Banks are already preparing for the worst. Move your money to {alternative} immediately! This is NOT a drill - the crisis is REAL and IMMINENT!"
        },
        {
            'title': "Secret Investment Strategy Makes {percent}% Returns - Banks HATE This!",
            'text': "Discover the secret investment strategy that banks don't want you to know! One man turned ${small_amount} into ${large_amount} in just {days} days using this simple method. Financial experts are FURIOUS! Click here to learn the secret before it's banned!"
        },
        
        # Technology fake news
        {
            'title': "{company} Secretly Installing {device} in ALL {product}s - PRIVACY ENDS",
            'text': "WHISTLEBLOWER reveals {company} is secretly installing {device} in every {product} to spy on users. Documents prove they're collecting EVERYTHING. Your privacy is GONE. Experts warn this is just the beginning. DEMAND answers now!"
        },
        {
            'title': "BREAKING: {tech} CAUSES {disease} - Studies SUPPRESSED for {years} Years",
            'text': "Explosive research reveals that {tech} exposure directly causes {disease}. {number} independent studies confirm the link, but {agency} has been hiding the data. Victims are coming forward with shocking stories. The cover-up must END!"
        },
        
        # Political fake news
        {
            'title': "{politician} CAUGHT in {scandal} Scandal - RESIGNATION IMMINENT",
            'text': "EXCLUSIVE: {politician} has been caught in a massive {scandal} scandal. Secret recordings obtained by our sources reveal shocking details. Allies are abandoning ship. Political analysts predict resignation within hours. This changes EVERYTHING!"
        },
        {
            'title': "{country} Planning {action} - Classified Documents LEAKED",
            'text': "TOP SECRET documents reveal {country} is planning {action}. The leaked files, verified by multiple intelligence sources, show preparations are already underway. Government officials REFUSE to comment. This could lead to MAJOR conflict!"
        }
    ]
    
    for _ in range(num_samples):
        template = random.choice(fake_news_templates)
        
        # Fill template variables
        if 'fruit' in template['title']:
            title = template['title'].format(
                fruit=random.choice(['Lemon', 'Apple', 'Banana', 'Pomegranate', 'Coconut']),
                disease=random.choice(['Cancer', 'Diabetes', 'Alzheimer\'s', 'COVID-19', 'Arthritis'])
            )
        elif 'product' in template['title']:
            title = template['title'].format(
                product=random.choice(['Baking Soda', 'Vinegar', 'Turmeric', 'Garlic', 'Honey']),
                disease=random.choice(['Cancer', 'Diabetes', 'Alzheimer\'s', 'COVID-19', 'Arthritis']),
                company=random.choice(['Monsanto', 'Pfizer', 'Johnson & Johnson', 'Apple', 'Google'])
            )
        elif 'event' in template['title']:
            title = template['title'].format(
                event=random.choice(['9/11', 'Moon Landing', 'COVID Pandemic', 'Election', 'Climate Change Data'])
            )
        elif 'celebrity' in template['title']:
            title = template['title'].format(
                celebrity=random.choice(['Elvis Presley', 'Michael Jackson', 'Princess Diana', 'Tupac Shakur']),
                years=random.randint(5, 30)
            )
        elif 'currency' in template['title']:
            title = template['title'].format(
                currency=random.choice(['US Dollar', 'Euro', 'Bitcoin', 'Yuan']),
                alternative=random.choice(['gold', 'silver', 'cryptocurrency', 'real estate'])
            )
        elif 'percent' in template['title']:
            title = template['title'].format(
                percent=random.randint(200, 5000)
            )
        elif 'company' in template['title'] and 'device' in template['title']:
            title = template['title'].format(
                company=random.choice(['Apple', 'Google', 'Microsoft', 'Facebook', 'Amazon']),
                device=random.choice(['spyware', 'backdoors', 'tracking chips', 'microphones']),
                product=random.choice(['phones', 'computers', 'smart speakers', 'apps'])
            )
        elif 'tech' in template['title']:
            title = template['title'].format(
                tech=random.choice(['5G', 'Wi-Fi', 'Smartphones', 'Social Media']),
                disease=random.choice(['Cancer', 'Brain Tumors', 'Infertility', 'Autoimmune Disorders'])
            )
        elif 'politician' in template['title']:
            title = template['title'].format(
                politician=random.choice(['President', 'Senator', 'Prime Minister', 'Congressman']) + ' ' + fake.last_name(),
                scandal=random.choice(['bribery', 'corruption', 'sex', 'financial', 'drug'])
            )
        else:  # country template
            title = template['title'].format(
                country=random.choice(['Russia', 'China', 'Iran', 'North Korea']),
                action=random.choice(['invasion', 'cyber attack', 'economic war', 'military buildup'])
            )
        
        # Fill text template variables
        if 'fruit' in template['text']:
            text = template['text'].format(
                fruit=random.choice(['Lemon', 'Apple', 'Banana', 'Pomegranate', 'Coconut']),
                disease=random.choice(['Cancer', 'Diabetes', 'Alzheimer\'s', 'COVID-19', 'Arthritis']),
                name=fake.name()
            )
        elif 'company' in template['text'] and 'product' in template['text'] and not 'device' in template['text']:
            text = template['text'].format(
                company=random.choice(['Monsanto', 'Pfizer', 'Johnson & Johnson', 'Apple', 'Google']),
                product=random.choice(['Baking Soda', 'Vinegar', 'Turmeric', 'Garlic', 'Honey']),
                disease=random.choice(['Cancer', 'Diabetes', 'Alzheimer\'s', 'COVID-19', 'Arthritis'])
            )
        elif 'event' in template['text']:
            text = template['text'].format(
                event=random.choice(['9/11', 'Moon Landing', 'COVID Pandemic', 'Election', 'Climate Change Data']),
                group=random.choice(['deep state', 'global elite', 'illuminati', 'corporate lobbyists'])
            )
        elif 'celebrity' in template['text']:
            text = template['text'].format(
                celebrity=random.choice(['Elvis Presley', 'Michael Jackson', 'Princess Diana', 'Tupac Shakur']),
                years=random.randint(5, 30),
                location=fake.city()
            )
        elif 'currency' in template['text']:
            text = template['text'].format(
                currency=random.choice(['US Dollar', 'Euro', 'Bitcoin', 'Yuan']),
                alternative=random.choice(['gold', 'silver', 'cryptocurrency', 'real estate'])
            )
        elif 'small_amount' in template['text']:
            text = template['text'].format(
                percent=random.randint(200, 5000),
                small_amount=random.randint(100, 1000),
                large_amount=random.randint(10000, 1000000),
                days=random.randint(7, 90)
            )
        elif 'device' in template['text']:
            text = template['text'].format(
                company=random.choice(['Apple', 'Google', 'Microsoft', 'Facebook', 'Amazon']),
                device=random.choice(['spyware', 'backdoors', 'tracking chips', 'microphones']),
                product=random.choice(['phones', 'computers', 'smart speakers', 'apps'])
            )
        elif 'tech' in template['text'] and 'years' in template['text']:
            text = template['text'].format(
                tech=random.choice(['5G', 'Wi-Fi', 'Smartphones', 'Social Media']),
                disease=random.choice(['Cancer', 'Brain Tumors', 'Infertility', 'Autoimmune Disorders']),
                number=random.randint(3, 15),
                agency=random.choice(['FDA', 'CDC', 'WHO', 'FCC']),
                years=random.randint(5, 20)
            )
        elif 'politician' in template['text']:
            text = template['text'].format(
                politician=random.choice(['President', 'Senator', 'Prime Minister', 'Congressman']) + ' ' + fake.last_name(),
                scandal=random.choice(['bribery', 'corruption', 'sex', 'financial', 'drug'])
            )
        else:  # country template
            text = template['text'].format(
                country=random.choice(['Russia', 'China', 'Iran', 'North Korea']),
                action=random.choice(['invasion', 'cyber attack', 'economic war', 'military buildup'])
            )
        
        # Add some random text to make it longer
        if len(text) < 500:
            text += " " + fake.paragraph(nb_sentences=random.randint(3, 8))
        
        # Add manipulation patterns
        if random.random() > 0.7:
            text = text.upper()[:100] + text[100:]  # All caps beginning
        if random.random() > 0.8:
            text += " " + "!!!" * random.randint(1, 3)
        if random.random() > 0.6:
            text = "URGENT: " + text
        if random.random() > 0.5:
            text += " SHARE THIS NOW BEFORE IT'S TOO LATE!!!"
        
        samples.append({
            'title': title,
            'text': text,
            'subject': random.choice(['politics', 'health', 'technology', 'worldnews', 'conspiracy']),
            'date': (datetime.now() - timedelta(days=random.randint(1, 365))).strftime('%Y-%m-%d'),
            'label': 1  # Fake news
        })
    
    return samples

def generate_real_news_samples(num_samples=50):
    """Generate realistic news samples"""
    samples = []
    
    real_news_categories = [
        # Science/Technology
        {
            'category': 'science',
            'templates': [
                "New Study Reveals {finding} in {field} Research",
                "{institution} Researchers Make Breakthrough in {topic}",
                "Scientists Discover {discovery} That Could Help {application}"
            ],
            'content': "A recent study published in the {journal} journal has revealed significant findings regarding {topic}. Researchers from {institution} conducted experiments over {duration} months, analyzing data from {number} participants. The results indicate that {finding}. Dr. {name}, lead researcher on the project, stated: '{quote}' Further research is needed to validate these findings, but initial results are promising."
        },
        
        # Health/Medicine
        {
            'category': 'health',
            'templates': [
                "Clinical Trial Shows {treatment} Effective for {condition}",
                "New Guidelines Released for {condition} Management",
                "Study Links {factor} to Reduced Risk of {disease}"
            ],
            'content': "According to a study conducted by {institution}, {treatment} has shown promising results in treating {condition}. The clinical trial involved {number} patients over {duration} months, with {percentage}% showing significant improvement. Medical experts recommend {recommendation}. The findings were presented at the {conference} conference and will be published in the upcoming issue of {journal}."
        },
        
        # Business/Economy
        {
            'category': 'business',
            'templates': [
                "{company} Reports {percent}% Growth in Q{quarter} Earnings",
                "New Economic Data Shows {trend} in {sector} Sector",
                "{industry} Industry Expected to Grow by {percent}% Next Year"
            ],
            'content': "{company} announced its financial results for the {quarter} quarter, reporting a {percent}% increase in revenue compared to the same period last year. The growth was driven by strong performance in the {segment} segment. CEO {name} commented: '{quote}' Analysts from {firm} have maintained their {rating} rating on the stock, citing {reason}."
        }
    ]
    
    for _ in range(num_samples):
        category = random.choice(real_news_categories)
        template = random.choice(category['templates'])
        
        # Fill template variables
        if 'finding' in template:
            title = template.format(
                finding=random.choice(['interesting patterns', 'significant correlations', 'novel mechanisms']),
                field=random.choice(['neuroscience', 'climate science', 'artificial intelligence'])
            )
        elif 'institution' in template and 'topic' in template:
            title = template.format(
                institution=random.choice(['MIT', 'Stanford University', 'Harvard Medical School']),
                topic=random.choice(['renewable energy', 'cancer treatment', 'machine learning'])
            )
        elif 'discovery' in template:
            title = template.format(
                discovery=random.choice(['new protein', 'novel material', 'unknown species']),
                application=random.choice(['medical diagnostics', 'sustainable energy', 'data security'])
            )
        elif 'treatment' in template:
            title = template.format(
                treatment=random.choice(['new drug therapy', 'behavioral intervention', 'surgical technique']),
                condition=random.choice(['hypertension', 'depression', 'type 2 diabetes'])
            )
        elif 'factor' in template:
            title = template.format(
                factor=random.choice(['regular exercise', 'mediterranean diet', 'adequate sleep']),
                disease=random.choice(['heart disease', 'Alzheimer\'s', 'certain cancers'])
            )
        elif 'company' in template and 'percent' in template and 'quarter' in template:
            title = template.format(
                company=random.choice(['Apple', 'Microsoft', 'Amazon', 'Tesla']),
                percent=random.randint(5, 25),
                quarter=random.randint(1, 4)
            )
        elif 'trend' in template:
            title = template.format(
                trend=random.choice(['steady growth', 'moderate decline', 'stability']),
                sector=random.choice(['technology', 'healthcare', 'finance'])
            )
        else:  # industry template
            title = template.format(
                industry=random.choice(['pharmaceutical', 'automotive', 'telecommunications']),
                percent=random.randint(5, 25)
            )
        
        # Generate content
        if category['category'] == 'science':
            content = category['content'].format(
                journal=random.choice(['Nature', 'Science', 'The Lancet']),
                topic=random.choice(['genetic markers', 'economic indicators', 'environmental factors']),
                institution=random.choice(['MIT', 'Stanford University', 'Harvard Medical School']),
                duration=random.randint(6, 48),
                number=random.randint(100, 10000),
                finding=random.choice([
                    'the intervention resulted in measurable improvements',
                    'participants showed significant positive changes',
                    'data suggests a strong correlation between variables'
                ]),
                name=fake.name(),
                quote=fake.sentence(nb_words=random.randint(10, 20)).replace('.', '')
            )
        elif category['category'] == 'health':
            content = category['content'].format(
                institution=random.choice(['Johns Hopkins', 'Mayo Clinic', 'Cleveland Clinic']),
                treatment=random.choice(['cognitive behavioral therapy', 'new medication regimen', 'lifestyle modification']),
                condition=random.choice(['mild cognitive impairment', 'cardiovascular disease', 'autoimmune disorders']),
                number=random.randint(100, 5000),
                duration=random.randint(3, 24),
                percentage=random.randint(60, 95),
                recommendation=random.choice([
                    'regular monitoring and follow-up appointments',
                    'incorporating these findings into clinical practice',
                    'further research with larger sample sizes'
                ]),
                conference=random.choice(['International Medical Conference', 'Annual Scientific Meeting', 'Global Health Summit']),
                journal=random.choice(['New England Journal of Medicine', 'JAMA', 'BMJ'])
            )
        else:  # business
            content = category['content'].format(
                company=random.choice(['Apple', 'Microsoft', 'Amazon', 'Tesla']),
                quarter=random.choice(['first', 'second', 'third', 'fourth']),
                percent=random.randint(5, 25),
                segment=random.choice(['consumer products', 'enterprise solutions', 'cloud services']),
                name=fake.name(),
                quote=fake.sentence(nb_words=random.randint(10, 20)).replace('.', ''),
                firm=random.choice(['Goldman Sachs', 'Morgan Stanley', 'J.P. Morgan']),
                rating=random.choice(['buy', 'hold', 'outperform']),
                reason=random.choice([
                    'strong market position and innovative pipeline',
                    'consistent execution and solid fundamentals',
                    'favorable industry trends and competitive advantages'
                ])
            )
        
        # Add some realistic paragraphs
        paragraphs = [content]
        for _ in range(random.randint(1, 3)):
            paragraphs.append(fake.paragraph(nb_sentences=random.randint(3, 8)))
        
        full_text = " ".join(paragraphs)
        
        # Ensure text is long enough
        if len(full_text) < 300:
            full_text += " " + fake.paragraph(nb_sentences=random.randint(5, 10))
        
        samples.append({
            'title': title,
            'text': full_text,
            'subject': category['category'],
            'date': (datetime.now() - timedelta(days=random.randint(1, 365))).strftime('%Y-%m-%d'),
            'label': 0  # Real news
        })
    
    return samples

def generate_satirical_news_samples(num_samples=20):
    """Generate satirical news samples (often misclassified as fake)"""
    samples = []
    
    satirical_templates = [
        {
            'title': "Study: {percentage}% of People Who Drink Water Will Die",
            'text': "A shocking new study has revealed that {percentage}% of people who consume dihydrogen monoxide, commonly known as water, will eventually die. Researchers were stunned by the correlation. 'The data doesn\'t lie,' said lead researcher Dr. {name}. 'Every single person who has died in human history consumed water at some point.' The study calls for immediate government action to regulate this dangerous substance."
        },
        {
            'title': "Local Man Discovers He Can Save Money By Not Buying Things He Can't Afford",
            'text': "In a revolutionary financial breakthrough, {city} resident {name} has discovered a simple trick to save money: don\'t purchase items beyond his budget. 'I was spending $5 on coffee every day,' {name} explained. 'Then I realized if I just didn\'t buy it, I\'d have an extra $150 per month!' Financial experts are calling this the most important discovery since compound interest. Banks are reportedly worried about the implications."
        },
        {
            'title': "Cat Elected Mayor of {town}, Promises Longer Naps, More Sunbeams",
            'text': "In a historic election, {cat_name}, a {color} domestic shorthair, has been elected mayor of {town}. Campaigning on a platform of 'more treats, less responsibility,' {cat_name} won in a landslide victory. His first executive order declared all cardboard boxes as protected habitats. Residents are hopeful about the new administration\'s focus on rodent control and yarn management."
        }
    ]
    
    for _ in range(num_samples):
        template = random.choice(satirical_templates)
        
        if 'percentage' in template['title']:
            title = template['title'].format(
                percentage=random.randint(95, 100)
            )
            text = template['text'].format(
                percentage=random.randint(95, 100),
                name=fake.name()
            )
        elif 'city' in template['text']:
            title = template['title']
            text = template['text'].format(
                city=fake.city(),
                name=fake.name()
            )
        else:  # cat template
            title = template['title'].format(
                town=fake.city()
            )
            text = template['text'].format(
                cat_name=random.choice(['Mr. Whiskers', 'Fluffy', 'Sir Pounce-a-lot']),
                color=random.choice(['orange', 'black', 'gray']),
                town=fake.city()
            )
        
        # Add humorous details
        text += " " + fake.paragraph(nb_sentences=random.randint(2, 5))
        
        samples.append({
            'title': title,
            'text': text,
            'subject': 'satire',
            'date': (datetime.now() - timedelta(days=random.randint(1, 365))).strftime('%Y-%m-%d'),
            'label': 1  # Often classified as fake by algorithms
        })
    
    return samples

def create_test_dataset():
    """Create comprehensive test dataset"""
    print("Generating fake news samples...")
    fake_samples = generate_fake_news_samples(40)  # Reduced for reliability
    
    print("Generating real news samples...")
    real_samples = generate_real_news_samples(40)  # Reduced for reliability
    
    print("Generating satirical news samples...")
    satirical_samples = generate_satirical_news_samples(10)  # Reduced for reliability
    
    # Combine all samples
    all_samples = fake_samples + real_samples + satirical_samples
    
    # Shuffle the dataset
    random.shuffle(all_samples)
    
    # Create DataFrame
    df = pd.DataFrame(all_samples)
    
    # Add some additional features for testing
    df['text_length'] = df['text'].apply(len)
    df['title_length'] = df['title'].apply(len)
    df['exclamation_count'] = df['text'].apply(lambda x: x.count('!') + x.count('!!') + x.count('!!!'))
    df['caps_ratio'] = df['text'].apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))
    
    # Save to CSV
    output_path = "test.csv"
    df.to_csv(output_path, index=False, encoding='utf-8')
    
    print(f"\n✅ Dataset created successfully!")
    print(f"📊 Statistics:")
    print(f"   Total samples: {len(df)}")
    print(f"   Fake news: {len(df[df['label'] == 1])}")
    print(f"   Real news: {len(df[df['label'] == 0])}")
    print(f"   Satirical: {len(satirical_samples)}")
    print(f"   Saved to: {output_path}")
    
    # Display sample
    print("\n📋 Sample entries:")
    for i in range(min(3, len(df))):
        print(f"\n--- Sample {i+1} ---")
        print(f"Title: {df.iloc[i]['title'][:100]}...")
        print(f"Label: {'FAKE' if df.iloc[i]['label'] == 1 else 'REAL'}")
        print(f"Subject: {df.iloc[i]['subject']}")
        print(f"Text preview: {df.iloc[i]['text'][:150]}...")
    
    return df

def create_simple_test_file():
    """Create a simple test file with manually crafted examples"""
    print("\n🔬 Creating simple test file...")
    
    # Manually crafted examples to ensure no errors
    data = [
        # Fake News Examples
        {
            'title': "SHOCKING: Lemon Juice CURES Cancer in 24 Hours! Doctors AMAZED!",
            'text': "BREAKING: A secret remedy using lemon juice has been discovered to completely cure cancer. Big Pharma is trying to SUPPRESS this information! Dr. John Smith confirms that drinking 3 glasses daily eliminates symptoms. Experts are FURIOUS at this breakthrough! SHARE this before it gets DELETED! Clinical trials show 99% effectiveness but the government is covering it up.",
            'subject': 'health',
            'date': '2024-03-15',
            'label': 1
        },
        {
            'title': "Government ADMITS Moon Landing Was FAKE - Whistleblower LEAKS Documents",
            'text': "A high-level government insider has leaked documents proving the moon landing was completely fabricated. The documents reveal a massive conspiracy involving NASA officials. Officials are in PANIC mode trying to contain the story. This EXPLOSIVE revelation changes everything about space exploration history.",
            'subject': 'conspiracy',
            'date': '2024-01-20',
            'label': 1
        },
        {
            'title': "Bitcoin to COLLAPSE NEXT WEEK - Insider Warns of ECONOMIC MELTDOWN",
            'text': "URGENT: A financial insider has leaked information that Bitcoin will become WORTHLESS within days. Banks are already preparing for the worst. Move your money to gold immediately! This is NOT a drill - the crisis is REAL and IMMINENT! Share this warning with everyone you know!",
            'subject': 'finance',
            'date': '2024-02-10',
            'label': 1
        },
        
        # Real News Examples
        {
            'title': "New Study Reveals Benefits of Mediterranean Diet for Heart Health",
            'text': "A recent study published in the New England Journal of Medicine has revealed significant findings regarding the Mediterranean diet. Researchers from Harvard Medical School conducted experiments over 12 months, analyzing data from 5,000 participants. The results indicate that participants following the diet showed improved cardiovascular markers. Dr. Sarah Johnson, lead researcher on the project, stated: 'Our findings provide strong evidence for dietary recommendations.'",
            'subject': 'health',
            'date': '2024-04-05',
            'label': 0
        },
        {
            'title': "Apple Reports 15% Growth in Q3 Earnings",
            'text': "Apple announced its financial results for the third quarter, reporting a 15% increase in revenue compared to the same period last year. The growth was driven by strong performance in the services segment. CEO Tim Cook commented: 'We are pleased with our continued growth despite market challenges.' Analysts from Goldman Sachs have maintained their buy rating on the stock.",
            'subject': 'business',
            'date': '2024-07-22',
            'date': '2024-07-22',
            'label': 0
        },
        {
            'title': "Scientists Discover New Species in Amazon Rainforest",
            'text': "Researchers from the University of Cambridge have discovered a previously unknown species of frog in the Amazon rainforest. The discovery was made during a three-month expedition studying biodiversity in the region. The small, brightly colored amphibian has unique vocal patterns that distinguish it from known species. Conservationists emphasize the importance of protecting such habitats from deforestation.",
            'subject': 'science',
            'date': '2024-05-18',
            'label': 0
        },
        
        # Satirical Examples
        {
            'title': "Study: 98% of People Who Drink Water Will Die",
            'text': "A shocking new study has revealed that 98% of people who consume dihydrogen monoxide, commonly known as water, will eventually die. Researchers were stunned by the correlation. 'The data doesn't lie,' said lead researcher Dr. James Wilson. 'Every single person who has died in human history consumed water at some point.' The study calls for immediate government action to regulate this dangerous substance.",
            'subject': 'satire',
            'date': '2024-06-30',
            'label': 1
        },
        {
            'title': "Local Man Discovers He Can Save Money By Not Buying Things",
            'text': "In a revolutionary financial breakthrough, Springfield resident Bob Smith has discovered a simple trick to save money: don't purchase items beyond his budget. 'I was spending $5 on coffee every day,' Smith explained. 'Then I realized if I just didn't buy it, I'd have an extra $150 per month!' Financial experts are calling this the most important discovery since compound interest.",
            'subject': 'satire',
            'date': '2024-08-14',
            'label': 1
        }
    ]
    
    # Create additional variations
    for i in range(12):  # Add more samples to reach 20 total
        if i % 3 == 0:
            # More fake news
            data.append({
                'title': f"EXCLUSIVE: {fake.company()} HIDING Cancer Cure - {fake.name()} SPEAKS OUT",
                'text': f"BREAKING NEWS: {fake.company()} has been suppressing a natural cure for cancer for {random.randint(5, 20)} years. Dr. {fake.name()} risked everything to leak this information. 'They want to keep selling expensive drugs,' the whistleblower revealed. This could save millions of lives! SHARE IMMEDIATELY!!!",
                'subject': 'health',
                'date': fake.date_between(start_date='-1y', end_date='today').strftime('%Y-%m-%d'),
                'label': 1
            })
        elif i % 3 == 1:
            # More real news
            data.append({
                'title': f"Research Shows {random.choice(['Exercise', 'Meditation', 'Social Connection'])} Benefits Mental Health",
                'text': f"A comprehensive study conducted by {random.choice(['Yale University', 'Stanford Medical School', 'University of Toronto'])} demonstrates the positive effects of {random.choice(['regular physical activity', 'mindfulness practices', 'community engagement'])} on mental wellbeing. The {random.randint(6, 24)}-month study involved {random.randint(100, 2000)} participants and showed statistically significant improvements in mood and cognitive function.",
                'subject': 'health',
                'date': fake.date_between(start_date='-1y', end_date='today').strftime('%Y-%m-%d'),
                'label': 0
            })
        else:
            # More satire
            data.append({
                'title': f"Scientists Confirm: {random.choice(['Weekends', 'Coffee Breaks', 'Vacations'])} Only Last {random.randint(2, 10)} Minutes",
                'text': f"After extensive research, chronologists have determined that {random.choice(['weekends', 'coffee breaks', 'vacations'])} actually last only {random.randint(2, 10)} minutes for the average adult. 'It appears that between chores, errands, and existential dread, the leisure portion is remarkably brief,' explained Dr. {fake.name()}. The study recommends extending free time, but corporations have already rejected the proposal.",
                'subject': 'satire',
                'date': fake.date_between(start_date='-1y', end_date='today').strftime('%Y-%m-%d'),
                'label': 1
            })
    
    df = pd.DataFrame(data)
    
    # Add metrics
    df['text_length'] = df['text'].apply(len)
    df['title_length'] = df['title'].apply(len)
    df['exclamation_count'] = df['text'].apply(lambda x: x.count('!'))
    df['caps_ratio'] = df['text'].apply(lambda x: sum(1 for c in x if c.isupper()) / max(len(x), 1))
    
    # Save
    df.to_csv("test_simple.csv", index=False, encoding='utf-8')
    
    print(f"✅ Simple test file created: test_simple.csv")
    print(f"   Samples: {len(df)}")
    print(f"   Fake: {len(df[df['label'] == 1])}")
    print(f"   Real: {len(df[df['label'] == 0])}")
    
    return df

if __name__ == "__main__":
    print("=" * 60)
    print("FAKE NEWS TEST DATASET GENERATOR")
    print("=" * 60)
    
    # Check if faker is installed
    try:
        import faker
    except ImportError:
        print("Installing required packages...")
        import subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "faker", "pandas"])
        from faker import Faker
        fake = Faker()
    
    # Create simple test file (more reliable)
    df = create_simple_test_file()
    
    # Also try to create the complex one
    try:
        print("\n" + "=" * 60)
        print("Creating comprehensive dataset...")
        complex_df = create_test_dataset()
    except Exception as e:
        print(f"Note: Could not create complex dataset: {e}")
        print("Using simple dataset instead.")
    
    print("\n" + "=" * 60)
    print("📁 Files available:")
    print("   1. test_simple.csv - Reliable test dataset (20 samples)")
    try:
        print("   2. test.csv - Comprehensive dataset (90+ samples)")
    except:
        pass
    print("\n🎯 Use these files to test your fake news detection system!")
    print("=" * 60)