import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
from sklearn.impute import SimpleImputer

plt.style.use('ggplot')

# --------------- Load Dataset -----------------------

customer = pd.read_csv(r"D:\Data Analyst- Projects\Task 2\archive (2)\olist_customers_dataset.csv")
print('Data loaded successfully......')
orders = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\olist_orders_dataset.csv')
order_items = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\olist_order_items_dataset.csv')
payments = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\olist_order_payments_dataset.csv')
reviews = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\olist_order_reviews_dataset.csv')
products = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\olist_products_dataset.csv')
sellers = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\olist_sellers_dataset.csv')
geolocation = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\olist_geolocation_dataset.csv')
category = pd.read_csv(r'D:\Data Analyst- Projects\Task 2\archive (2)\product_category_name_translation.csv')

customer.head()
customer.info()
customer.describe(include='all')

orders.info()
orders.head()
orders.describe(include = 'all')

order_items.info()
order_items.head()
order_items.describe(include = 'all')

payments.info()
payments.head()
payments.describe(include = 'all')

reviews.info()
reviews.head()
reviews.describe(include = 'all')

products.info()
products.head()
products.describe(include = 'all')

sellers.info()
sellers.head()
sellers.describe(include = 'all')

geolocation.info()
geolocation.head()
geolocation.describe(include = 'all')

category.info()
category.head()
category.describe(include = 'all')


# ------------Type Casting ----------------------
print("\n----------- Type Casting -----------------")
print(customer.dtypes)

orders['order_purchase_timestamp']=pd.to_datetime(orders['order_purchase_timestamp'])
orders['order_approved_at'] = pd.to_datetime(orders['order_approved_at'])
orders['order_delivered_carrier_date'] = pd.to_datetime(orders['order_delivered_carrier_date'])
orders['order_delivered_customer_date'] = pd.to_datetime(orders['order_delivered_customer_date'])
orders['order_estimated_delivery_date'] = pd.to_datetime(orders['order_estimated_delivery_date'])

print("\n ",orders.dtypes)

order_items['shipping_limit_date'] = pd.to_datetime(order_items['shipping_limit_date'])
print('\n ',order_items.dtypes)

print('\n ',payments.dtypes)

reviews['review_creation_date'] = pd.to_datetime(reviews['review_creation_date'])
reviews['review_answer_timestamp'] = pd.to_datetime(reviews['review_answer_timestamp'])
print("\n ",reviews.dtypes)

print("\n ",products.dtypes)
print("\n ",sellers.dtypes)
print("\n ",geolocation.dtypes)
print("\n ",category.dtypes)

# ----------- Missing Values ------------------
print('\n.............Missing Values of Customer...........')
print(customer.isnull().sum())

print('\n.............Missing Values of Orders...........')
print(orders.isnull().sum())
orders['order_approved_at'] = orders['order_approved_at'].fillna('Not Approved')
# print(orders['order_approved_at'])


print('\n.............Missing Values of Order_items...........')
print(order_items.isnull().sum())

print('\n.............Missing Values of Order_payment...........')
print(payments.isnull().sum())

print('\n.............Missing Values of Order_reviews...........')
print(reviews.isnull().sum())
reviews['review_comment_title'] = reviews['review_comment_title'].fillna("No Title")
# print(reviews['review_comment_title'])

reviews['review_comment_message'] = reviews['review_comment_message'].fillna("No comment")
# print(reviews['review_comment_message'])


print('\n.............Missing Values of Products...........')
print(products.isnull().sum())

numeric_col = products.select_dtypes(include=['int64', 'float64']).columns
imputer = SimpleImputer(strategy='mean')

products[numeric_col] = imputer.fit_transform(products[numeric_col])

print('\n.............Missing Values of Sellers...........')
print(sellers.isnull().sum())

print('\n.............Missing Values of Geolocation...........')
print(geolocation.isnull().sum())




# ---------------------Duplicate Records ------------------------

duplicate_customer = customer.duplicated().sum()
print(f'\n Duplicated records of customer : {duplicate_customer}')

duplicate_orders = orders.duplicated().sum()
print(f'\n Duplicated records of orders: {duplicate_orders}')

duplicate_order_items = order_items.duplicated().sum()
print(f'\n Duplicated records of order_items : {duplicate_order_items}')

duplicate_reviews = reviews.duplicated().sum()
print(f'\n Duplicated records of reviews : {duplicate_reviews}')

duplicate_payments = payments.duplicated().sum()
print(f'\n Duplicated records of payments : {duplicate_payments}')

duplicate_products = products.duplicated().sum()
print(f'\n Duplicated records of products : {duplicate_products}')

duplicate_sellers = sellers.duplicated().sum()
print(f'\n Duplicated records of sellers : {duplicate_sellers}')

duplicate_geolocation = geolocation.duplicated().sum()
print(f'\n Duplicated records of geolocation : {duplicate_geolocation}')
geolocation = geolocation.drop_duplicates()
print(f'\nAfter removing duplicates -> Shape: {geolocation.shape}')


duplicate_category = category.duplicated().sum()
print(f'\n Duplicated records of category  : {duplicate_category}')


# ----------------- Numerical Analysis-------------------------

print("\n",payments.describe())

payments['payment_value'].hist(figsize = (8,5))
plt.title('Payment Distribution')
plt.show()


#----------------Categorical Analysis--------------------
print("\n",payments['payment_value'].value_counts())

sns.countplot(data=payments, x = 'payment_type')
plt.xticks(rotation = 45)
plt.show()


#----------- Order by Status ----------------------
orders['order_status'].value_counts()

sns.countplot(data=orders , x = 'order_status')
plt.xticks(rotation = 45)
plt.show()



#------------------Customer State Analysis ---------------------
customer_orders = customer.merge(orders, on = 'customer_id')

# Top State
customer_orders['customer_state'].value_counts().head(10)

customer_orders['customer_state'].value_counts().head(10).plot(kind = 'bar')
plt.title('Top States')
plt.show()


# ------------------Monthly orders Trend ---------------------------

orders['Month'] = orders['order_purchase_timestamp'].dt.to_period('M')

monthly = orders.groupby('Month').size()

monthly.plot(figsize = (12,5))
plt.title('Monthly Orders')
plt.show()


#------------------Revenue Analysis -------------------

sales = order_items.merge(products, on = 'product_id')

sales = sales.merge(category, on = 'product_category_name')

revenue = sales.groupby('product_category_name_english')['price'].sum().sort_values(ascending = False)
print(revenue.head(10))

revenue.head(10).plot(kind = 'bar')
plt.title('Top Revenue Categories')
plt.show()


# -----------------------Review Score ------------------

reviews['review_score'].value_counts().sort_index()

sns.countplot(data = reviews, x = 'review_score')
plt.show()



# --------------------Delivery Time ---------------------

orders['delivery_days'] = (orders['order_delivered_customer_date'] - orders['order_purchase_timestamp']).dt.days

orders['delivery_days'].describe()

orders['delivery_days'].hist()
plt.show()



# ------------------ Hypothesis Testing -------------------

delivery_review = orders.merge(reviews, on = 'order_id')

sns.boxplot(data = delivery_review, x = 'review_score',y = 'delivery_days')
plt.show()



# --------------------Correlation ------------------------


numeric = payments.select_dtypes(include = np.number)

plt.figure(figsize = (8,6))
sns.heatmap(numeric.corr(), annot = True, cmap = 'coolwarm')
plt.show()


#--------------------Outlier Detection ---------------------
sns.boxplot(x = payments['payment_value'])
plt.show()


# ------------ Key Insights -------------

# The dataset contains approximately 100,000 orders.
# Most orders were successfully delivered.
# Credit cards are the most frequently used payment method.
# São Paulo has the largest customer base.
# Bed, Bath & Table products generate the highest revenue.
# Most customers give 5-star reviews.
# Some payment values are outliers.
# Longer delivery times tend to be associated with lower review scores.



