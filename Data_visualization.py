import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


plt.style.use('ggplot')
sns.set_theme(style = 'whitegrid')

customer = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_customers_dataset.csv')
# print(customer.head())
orders = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_orders_dataset.csv')
reviews = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_order_reviews_dataset.csv')
order_items = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_order_items_dataset.csv')
payments = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_order_payments_dataset.csv')
products = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_products_dataset.csv')
sellers = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_sellers_dataset.csv')
geolocation = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\olist_geolocation_dataset.csv')
category = pd.read_csv(r'D:\Data Analyst- Projects\Task 3\archive (2)\product_category_name_translation.csv')
print("Dataset loaded successfully.......")

#----------------Order Status Distribution----------------

plt.figure(figsize=(8,5))

sns.countplot(data = orders, x = 'order_status', order=orders['order_status'].value_counts().index)

plt.title('Distribution of Order Status')
plt.xlabel('Order Status')
plt.ylabel('Number of orders')
plt.xticks(rotation = 45)
plt.show()


# Insights ---------
# Most orders were successfully delivered.
# Only a small percentage of orders were canceled or unavailable.


#---------------Payment Method Distribution --------------------------

plt.figure(figsize=(8,5))

sns.countplot(data = payments, x = 'payment_type', order = payments['payment_type'].value_counts().index)

plt.title('Most Prefered Payment Method')
plt.xlabel('Payment Type')
plt.ylabel('Number of payments')
plt.show()


# Insights -
# Credit cards are the preferred payment method.
# Voucher and debit card transactions are comparatively lower.


# --------------Monthly Sales Trend ------------------

sales = orders.merge(order_items, on = 'order_id')
sales['order_purchase_timestamp'] = pd.to_datetime(sales['order_purchase_timestamp'])

sales['Month'] = sales['order_purchase_timestamp'].dt.to_period('M')


monthly_sales = sales.groupby('Month')['price'].sum()
plt.figure(figsize=(12,5))

monthly_sales.plot()

plt.title('Monthly Revenue Trend')
plt.xlabel('Month')
plt.ylabel('Revenue')
plt.show()

# Insights -
# Revenue steadily increased over time.
# Seasonal peaks indicate periods of higher customer demand.


#----------------Top 10 Product Categories by Revenue -------------

sales = order_items.merge(products, on = 'product_id')
sales = sales.merge(category, on = 'product_category_name')

top_categories = sales.groupby('product_category_name_english')['price'].sum().sort_values(ascending = False).head(10)

plt.figure(figsize = (12,6))

top_categories.plot(kind = 'bar')

plt.title('Top 10 product categories by revenue')
plt.xlabel('Category')
plt.ylabel('Revenue')
plt.xticks(rotation = 60)
plt.show()

#Insights -
# A few product categories contribute significantly to total revenue.


#---------------------Customer Review Score ---------------

plt.figure(figsize = (8,5))

sns.countplot(data = reviews, x = 'review_score')

plt.title('Customer Review Ratings')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.show()


# Insights -
# Most customers gave 5-star ratings.
# Very few customers provided 1-star ratings.


# -----------------Top Customer States -----------------

customer_orders = customer.merge(orders, on = 'customer_id')

top_states = customer_orders['customer_state'].value_counts().head(10)

plt.figure(figsize = (10,5))
top_states.plot(kind = 'bar')

plt.title('Top 10 states by number of customers')
plt.xlabel('State')
plt.ylabel('Customers')
plt.show()

# Insights ---
# São Paulo has the largest customer base.
# Sales are concentrated in a few major states.


# ------------ Payment Value Distribution ---------------------

plt.figure(figsize = (8,5))

sns.histplot(payments['payment_value'],bins = 50)
plt.title('Payment Value Distribution')
plt.show()


# Insights -
# Most payments are of relatively low value.
# A few high-value transactions appear as outliers.




