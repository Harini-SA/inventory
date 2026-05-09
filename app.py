from flask import Flask, render_template, request, jsonify, redirect, session, abort
from flask_caching import Cache
import os
import joblib

from werkzeug.security import generate_password_hash, check_password_hash
from flask_sqlalchemy import SQLAlchemy
from functools import wraps
from datetime import date, timedelta, datetime
import plotly.io as pio
from src.utils import (
    plot_forecasts,
    plot_decomposition,
    plot_model_comparison,
    plot_heatmap,
    plot_radar_chart
)

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "fallback_dev_key")

basedir = os.path.abspath(os.path.dirname(__file__))
# Note: On PythonAnywhere, ensure the 'instance' folder exists in your project home.
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + os.path.join(basedir, "instance", "inventory.db")
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# Cache Config
app.config["CACHE_TYPE"] = "SimpleCache"
app.config["CACHE_DEFAULT_TIMEOUT"] = 300

db = SQLAlchemy(app)
cache = Cache(app)

@cache.memoize()
def load_results():
    return joblib.load("data/forecast_results.pkl")
    
class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(50), nullable=False, unique=True)
    email = db.Column(db.String(100))
    password = db.Column(db.String(255), nullable=False)
    role = db.Column(db.Enum("admin", "staff"), nullable=False)
    status = db.Column(db.String(20), default="active")
    is_logged_in = db.Column(db.Boolean, default=False)  # LOGIN STATUS


class InventoryReport(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    product_name = db.Column(db.String(100), nullable=False)
    category = db.Column(db.String(100))
    quantity = db.Column(db.Integer, nullable=False)
    type = db.Column(db.String(20))  # received / issued / expired / damaged
    status = db.Column(db.String(20), default="pending")
    reason = db.Column(db.Text)  # STAFF reason
    admin_remark = db.Column(db.Text)  # ADMIN rejection remark
    staff_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    batch_id = db.Column(db.Integer, db.ForeignKey("batch.id"))
    cost = db.Column(db.Float, default=0.0)  # Cost/Value of transaction
    created_at = db.Column(db.DateTime, default=db.func.now())


class Product(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    product_id = db.Column(db.String(50))  # Custom Product ID / SKU
    name = db.Column(db.String(100))
    category = db.Column(db.String(50))
    unit = db.Column(db.String(20))
    quantity = db.Column(db.Integer)
    expiry_date = db.Column(db.Date)
    purchase_price = db.Column(db.Float, default=0.0)
    selling_price = db.Column(db.Float, default=0.0)


class Batch(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    product_id = db.Column(db.Integer, db.ForeignKey("product.id"), nullable=False)
    product_name = db.Column(db.String(100))
    sku = db.Column(db.String(50))  # Custom Product ID / SKU
    quantity = db.Column(db.Integer, nullable=False)  # Initial qty
    current_quantity = db.Column(db.Integer, nullable=False)  # Remaining qty
    expiry_date = db.Column(db.Date)
    cost = db.Column(db.Float, default=0.0)  # Total Cost for this batch
    status = db.Column(db.String(20), default="approved")
    created_at = db.Column(db.DateTime, default=db.func.now())
    product = db.relationship("Product", backref=db.backref("batches", lazy=True))


# --- Purchase Order Models ---
class Supplier(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False, unique=True)
    contact_info = db.Column(db.String(255))
    created_at = db.Column(db.DateTime, default=db.func.now())


class PurchaseOrder(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    supplier_id = db.Column(db.Integer, db.ForeignKey("supplier.id"), nullable=False)
    expected_delivery_date = db.Column(db.Date)
    status = db.Column(
        db.String(20), default="pending"
    )  # pending, received, partial, cancelled
    created_at = db.Column(db.DateTime, default=db.func.now())
    supplier = db.relationship("Supplier", backref=db.backref("orders", lazy=True))
    items = db.relationship(
        "PurchaseOrderItem", backref="order", lazy=True, cascade="all, delete-orphan"
    )


class PurchaseOrderItem(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    purchase_order_id = db.Column(
        db.Integer, db.ForeignKey("purchase_order.id"), nullable=False
    )
    product_name = db.Column(
        db.String(100), nullable=False
    )  # Store name directly as product might be deleted or new
    quantity = db.Column(db.Integer, nullable=False)
    expected_price = db.Column(db.Float, default=0.0)
    received_quantity = db.Column(db.Integer, default=0)


# --- Order model for automated order fulfilment ---
class Order(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    product_id = db.Column(db.Integer, db.ForeignKey("product.id"))
    staff_id = db.Column(db.Integer, db.ForeignKey("users.id"))  # NEW: track staff
    quantity = db.Column(db.Integer, nullable=False)
    status = db.Column(db.String(20), default="pending")  # pending, fulfilled, failed
    created_at = db.Column(db.DateTime, default=db.func.now())


# --- Message Model ---
class Message(db.Model):
    __tablename__ = "messages"
    id = db.Column(db.Integer, primary_key=True)
    sender_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    recipient_id = db.Column(db.Integer, db.ForeignKey("users.id"), nullable=False)
    content = db.Column(db.Text, nullable=False)
    is_read = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=db.func.now())
    sender = db.relationship(
        "User", foreign_keys=[sender_id], backref="sent_messages_rel"
    )
    recipient = db.relationship(
        "User", foreign_keys=[recipient_id], backref="received_messages_rel"
    )
class AuditLog(db.Model):
    __tablename__ = "audit_logs"
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey("users.id"))
    action = db.Column(db.String(100), nullable=False)
    details = db.Column(db.Text)
    ip_address = db.Column(db.String(45))
    # Use Asia/Kolkata timezone for created_at
    created_at = db.Column(db.DateTime, default=datetime.now)

    user = db.relationship("User", backref=db.backref("audit_logs", lazy=True))


def log_activity(action, details):
    """Utility function to log user actions for auditing."""
    user_id = session.get("user_id")
    ip_address = request.remote_addr
    log = AuditLog(user_id=user_id, action=action, details=details, ip_address=ip_address)
    db.session.add(log)
    db.session.commit()    


# --- Decorators ---
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if "user_id" not in session or session.get("role") != "admin":
            return redirect("/login")

        user = User.query.get(session["user_id"])
        if not user or user.status != "active":
            session.clear()
            return redirect("/login")

        return f(*args, **kwargs)

    return decorated_function



def staff_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session or session.get("role") != "staff":
            return redirect("/login")
        user = User.query.get(session["user_id"])
        if user.status != "active":
            return "Account disabled"
        return f(*args, **kwargs)

    return decorated


# --- Security Headers ---
@app.after_request
def add_header(response):
    """
    Disable caching for all routes to prevent users from accessing 
    protected pages via the back button after logging out.
    """
    response.headers["Cache-Control"] = "no-cache, no-store, must-revalidate, public, max-age=0"
    response.headers["Pragma"] = "no-cache"
    response.headers["Expires"] = "0"
    return response


# --- Auth ---
@app.route("/login", methods=["GET", "POST"])
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form["username"]
        password = request.form["password"]

        user = User.query.filter_by(username=username).first()

        if not user:
            return render_template("login.html", error="Invalid username or password")

        if not check_password_hash(user.password, password):
            return render_template("login.html", error="Invalid username or password")

        user.is_logged_in = True
        db.session.commit()

        if user.status != "active":
            return render_template("login.html", error="Account disabled by admin")

        session["user_id"] = user.id
        session["role"] = user.role

        log_activity("Login", f"User {user.username} logged in successfully")

        if user.role == "admin":
            return redirect("/admin/dashboard")
        else:
            return redirect("/staff/dashboard")

    return render_template("login.html")



# --- Admin Panel Routes ---
@app.route("/admin/dashboard")
@admin_required
def admin_dashboard():
    return render_template("admin_dashboard.html")


@app.route("/admin/dashboard-data")
@admin_required
def dashboard_data():
    total_products = Product.query.count()
    total_stock = db.session.query(db.func.sum(Product.quantity)).scalar() or 0
    low_stock = Product.query.filter(Product.quantity < 10).count()

    # Expired count from Batch table (only batches with remaining stock and valid expiry)
    expired = Batch.query.filter(
        Batch.status == "approved",
        Batch.current_quantity > 0,
        Batch.expiry_date.isnot(None),
        Batch.expiry_date != "0000-00-00",
        Batch.expiry_date < date.today(),
    ).count()

    unread_messages = Message.query.filter_by(recipient_id=session["user_id"], is_read=False).count()
    pending_approvals = InventoryReport.query.filter_by(status="pending").count()

    return jsonify(
        {
            "total_products": total_products,
            "total_stock": total_stock,
            "low_stock": low_stock,
            "expired": expired,
            "unread_messages": unread_messages,
            "pending_approvals": pending_approvals,
        }
    )


@app.route("/admin/expired-products")
@admin_required
def expired_products():
    # Get expired batches with remaining stock and valid expiry
    expired_batches = Batch.query.filter(
        Batch.status == "approved",
        Batch.current_quantity > 0,
        Batch.expiry_date.isnot(None),
        Batch.expiry_date != "0000-00-00",
        Batch.expiry_date < date.today(),
    ).all()
    results = []
    for batch in expired_batches:
        # Get product details for unit/category
        product = Product.query.get(batch.product_id)
        results.append(
            {
                "name": batch.product_name,
                "category": product.category if product else "Unknown",
                "quantity": batch.current_quantity,
                "unit": product.unit if product else "Unit",
                "expiry_date": (
                    batch.expiry_date.strftime("%Y-%m-%d")
                    if hasattr(batch.expiry_date, "strftime")
                    else str(batch.expiry_date)
                ),
            }
        )

    return jsonify(results)


@app.route("/admin/inventory")
@admin_required
def inventory():
    products = Product.query.all()
    return render_template("admin_inventory.html", products=products)


@app.route("/admin/add-product", methods=["POST"])
@admin_required
def add_product():
    data = request.json

    product = Product(
        product_id=data.get("product_id"),  # New Field
        name=data["name"],
        category=data["category"],
        quantity=data["quantity"],  # map stock → quantity
        unit=data["unit"],
        purchase_price=float(data.get("purchase_price", 0)),
        selling_price=float(data.get("selling_price", 0)),
    )

    db.session.add(product)
    db.session.commit()
    log_activity("Add Product", f"Added new product: {product.name} (ID: {product.product_id}) with initial quantity {product.quantity}")

    return jsonify({"message": "Product added successfully"})


@app.route("/admin/edit-product/<int:id>", methods=["PUT"])
@admin_required
def edit_product(id):
    data = request.get_json()

    product = Product.query.get(id)
    if not product:
        return jsonify({"message": "Product not found"}), 404

    old_name = product.name
    new_name = data.get("name")

    # Update Name project-wide if changed
    if new_name and new_name != old_name:
        product.name = new_name
        
        # Update Batch table records with this name
        Batch.query.filter_by(product_name=old_name).update({"product_name": new_name})
        
        # Update InventoryReport table records with this name
        InventoryReport.query.filter_by(product_name=old_name).update({"product_name": new_name})
        
        # Update PurchaseOrderItem table records with this name
        PurchaseOrderItem.query.filter_by(product_name=old_name).update({"product_name": new_name})

    description = f"Updated product {old_name}: "
    updates = []
    if new_name and new_name != old_name:
        updates.append(f"Name {old_name} -> {new_name}")
    if "quantity" in data:
        updates.append(f"Quantity -> {data['quantity']}")
    if "purchase_price" in data:
        updates.append(f"Purchase Price -> {data['purchase_price']}")
    if "selling_price" in data:
        updates.append(f"Selling Price -> {data['selling_price']}")
    
    log_activity("Edit Product", description + ", ".join(updates))
    if "quantity" in data:
        product.quantity = int(data["quantity"])
    if "purchase_price" in data:
        product.purchase_price = float(data["purchase_price"])
    if "selling_price" in data:
        product.selling_price = float(data["selling_price"])

    db.session.commit()

    return jsonify({"message": "Product updated successfully"})


@app.route("/admin/delete-product/<int:id>", methods=["DELETE"])
@admin_required
def delete_product(id):
    product = Product.query.get_or_404(id)

    Order.query.filter_by(product_id=id).delete()

    db.session.delete(product)
    db.session.commit()
    log_activity("Delete Product", f"Deleted product: {product.name} (ID: {product.id})")

    return jsonify({"message": "Product deleted"})


@app.route("/admin/approvals")
@admin_required
def admin_approvals():
    pending_requests = InventoryReport.query.filter_by(status="pending").all()
    return render_template("admin_approvals.html", requests=pending_requests)


@app.route("/admin/pending-approvals")
@admin_required
def pending_approvals():
    reports = (
        InventoryReport.query.filter_by(status="pending")
        .order_by(InventoryReport.created_at.desc())
        .all()
    )
    data = []
    for r in reports:
        staff = User.query.get(r.staff_id)
        data.append(
            {
                "id": r.id,
                "staff_name": staff.username if staff else "Unknown",
                "item": r.product_name,
                "type": r.type,  # 'issued', 'received', 'expired', 'damaged'
                "quantity": r.quantity,
                "reason": r.reason,
                "cost": r.cost,
                "date": r.created_at.strftime("%Y-%m-%d"),
                "status": r.status,
            }
        )
    return jsonify(data)


@app.route("/admin/staff")
@admin_required
def admin_staff():
    return render_template("admin_staff.html")


@app.route("/admin/staff-data")
@admin_required
def staff_data():
    staff = User.query.filter_by(role="staff").all()

    return jsonify(
        [
            {
                "id": s.id,
                "name": s.username,
                "email": s.email if s.email else s.username + "@gmail.com",  # fallback to demo
                "status": s.status,
                "staff_status": (
                    "active"
                    if (s.is_logged_in and s.status == "active")
                    else "inactive"
                ),
            }
            for s in staff
        ]
    )


@app.route("/admin/add-staff", methods=["POST"])
@admin_required
def add_staff():
    data = request.json

    staff = User(
        username=data["name"],
        email=data.get("email"),
        password=generate_password_hash(data["password"]),  # later hash this
        role="staff",
        status="active",
    )

    db.session.add(staff)
    db.session.commit()
    log_activity("Add Staff", f"Added new staff member: {staff.username} ({staff.email})")

    return jsonify({"message": "Staff added"})


@app.route("/admin/toggle-staff/<int:id>", methods=["POST"])
@admin_required
def toggle_staff(id):
    staff = User.query.get_or_404(id)

    if staff.status == "active":
        staff.status = "inactive"
        staff.is_logged_in = False
    else:
        staff.status = "active"

    db.session.commit()
    log_activity("Toggle Staff Status", f"Toggled status of {staff.username} to {staff.status}")

    return jsonify({"message": "Status updated"})


@app.route("/admin/reports-data")
@admin_required
def reports_data():
    reports = InventoryReport.query.order_by(InventoryReport.created_at.desc()).all()

    return jsonify(
        [
            {
                "date": r.created_at.strftime("%Y-%m-%d"),
                "product": r.product_name,
                "category": r.category,
                "quantity": r.quantity,
                "type": r.type,
                "status": r.status,
                "cost": r.cost,
            }
            for r in reports
        ]
    )


@app.route("/admin/reports")
@admin_required
def reports():
    """reports = InventoryReport.query.order_by(InventoryReport.date.desc()).all()"""
    return render_template("report.html", reports=None)


# --- Staff Panel Routes ---
@app.route("/staff/dashboard")
@staff_required
def staff_dashboard():
    return render_template("staff_dashboard.html")


@app.route("/staff/recent-transactions")
@staff_required
def recent_transactions():
    transactions = (
        InventoryReport.query.filter_by(staff_id=session["user_id"])
        .filter(InventoryReport.status == "approved")
        .filter(InventoryReport.type.in_(["issued", "received"]))
        .order_by(InventoryReport.created_at.desc())
        .limit(5)
        .all()
    )
    return jsonify(
        [
            {
                "product": t.product_name,
                "type": t.type,
                "quantity": t.quantity,
                "date": t.created_at.strftime("%Y-%m-%d"),
                "cost": t.cost,  # Add cost to response
            }
            for t in transactions
        ]
    )


@app.route("/staff/update-stock-page")
@staff_required
def update_stock_page():
    return render_template("staff_update_stock.html")


@app.route("/staff/update-stock", methods=["POST"])
@staff_required
def staff_update_stock():
    data = request.json

    product_name = data.get("product")
    update_type = data.get("update_type")
    quantity = int(data.get("quantity", 0))
    reason = data.get("reason")

    if update_type == "add":
        report_type = "received"
    elif update_type == "reduce":
        report_type = "issued"
    else:
        return jsonify({"msg": "Invalid update type"}), 400

    # Get product category from DB
    product = Product.query.filter_by(name=product_name).first()
    if not product:
        return jsonify({"msg": "Product not found"}), 404

    report = InventoryReport(
        product_name=product_name,
        category=product.category,
        quantity=quantity,
        type=report_type,
        reason=reason,
        staff_id=session["user_id"],
        status="pending",
        cost=quantity
        * (
            product.selling_price if report_type == "issued" else product.purchase_price
        ),
    )

    db.session.add(report)
    db.session.commit()
    log_activity("Stock Request", f"Requested {report_type} of {quantity} {product_name}. Reason: {reason}")

    return jsonify({"message": "Stock request submitted for approval"})


@app.route("/staff/products")
@staff_required
def staff_products():
    products = Product.query.all()
    return jsonify(
        [
            {
                "id": p.id,
                "name": p.name,
                "quantity": p.quantity,
                "unit": p.unit,
                "selling_price": p.selling_price,  # Add selling price
            }
            for p in products
        ]
    )


@app.route("/staff/sync-offline-stock", methods=["POST"])
@staff_required
def sync_offline_stock():
    data = request.json

    product_name = data.get("product")
    update_type = data.get("update_type")
    quantity = int(data.get("quantity", 0))
    reason = data.get("reason")

    product = Product.query.filter_by(name=product_name).first()
    if not product:
        return jsonify({"msg": "Product not found"}), 404
    if update_type == "add":
        report_type = "received"
    elif update_type == "reduce":
        report_type = "issued"
    else:
        return jsonify({"msg": "Invalid update type"}), 400

    report = InventoryReport(
        product_name=product.name,
        category=product.category,
        quantity=quantity,
        type=report_type,
        reason=reason + " (offline synced)",
        staff_id=session["user_id"],
        status="pending",
        cost=quantity
        * (
            product.selling_price if report_type == "issued" else product.purchase_price
        ),
    )
    db.session.add(report)
    db.session.commit()
    log_activity("Offline Stock Sync", f"Synced offline {report_type} of {quantity} {product.name}")

    return jsonify({"message": "Offline stock update synced"})


@app.route("/staff/receive-goods", methods=["GET", "POST"])
@staff_required
def staff_receive_goods():
    if request.method == "POST":
        try:
            data = request.json
        except Exception as e:
            return jsonify({"message": "Invalid JSON"}), 400

        po_id = data.get("po_id")
        items = data.get("items", [])

        if not items:
            return jsonify({"message": "No items received"}), 400

        # If PO ID exists, we are fulfilling a PO
        po = None
        if po_id:
            po = PurchaseOrder.query.get(po_id)
            if not po:
                return jsonify({"message": "Invalid PO ID"}), 400

        try:
            for item in items:
                product_name = item.get("product")
                product_id_input = item.get("product_id")  # Get Product ID from input
                quantity = int(item.get("quantity", 0))
                expiry_date = item.get("expiry_date")
                supplier = item.get("supplier")  # From PO or Manual
                remarks = item.get("remarks", "")
                damage_issue = item.get("issues", "")  # Any damage reported

                if not expiry_date or expiry_date == "0000-00-00":
                    expiry_date = None
                elif isinstance(expiry_date, str):
                    try:
                        expiry_date = datetime.strptime(expiry_date, "%Y-%m-%d").date()
                    except ValueError:
                        expiry_date = None

                # 1. Update Product Stock (or Create if new)
                product = Product.query.filter(Product.name.ilike(product_name)).first()
                if not product:
                    # Auto-create product if it doesn't exist (from PO)
                    product = Product(
                        name=product_name,
                        category="Uncategorized",
                        quantity=0,
                        unit="Unit",
                    )
                    db.session.add(product)
                    db.session.flush()  # get ID

                # Update Product ID if provided and not already set/different
                if product_id_input:
                    # Check if another product already has this ID to prevent IntegrityError
                    existing_by_id = Product.query.filter(Product.product_id.ilike(product_id_input)).first()
                    if existing_by_id and existing_by_id.id != product.id:
                        db.session.rollback()
                        return jsonify({"message": f"Product ID {product_id_input} is already used by another product ({existing_by_id.name})"}), 400
                    
                    product.product_id = product_id_input

                # Check for damages before adding to stock
                received_stock = quantity
                damaged_qty = 0
                if damage_issue and "damaged" in damage_issue.lower():
                    pass

                po_item_cost = 0.0
                if po:
                    po_item = PurchaseOrderItem.query.filter_by(
                        purchase_order_id=po.id, product_name=product_name
                    ).first()
                    if po_item:
                        po_item.received_quantity += quantity
                        po_item_cost = (
                            po_item.expected_price * quantity
                        )  # Store Total Cost for this batch

                # Create Batch Record
                batch = Batch(
                    product_id=product.id,
                    product_name=product.name,
                    sku=(
                        product_id_input if product_id_input else product.product_id
                    ),  # Use input SKU or existing product SKU
                    quantity=quantity,
                    current_quantity=quantity,
                    expiry_date=expiry_date,
                    status="pending",
                    cost=(
                        po_item_cost if po else 0.0
                    ),  # Use PO cost or 0 if manual (could add manual cost input later)
                )
                db.session.add(batch)
                db.session.flush() # Get batch ID

                report = InventoryReport(
                    product_name=product.name,
                    category=product.category,
                    quantity=quantity,
                    type="received",
                    status="pending",  # Still needs admin confirmation
                    staff_id=session["user_id"],
                    batch_id=batch.id,
                    reason=f"PO #{po_id if po_id else 'Direct'}: {supplier}. Expiry: {expiry_date}. {remarks} {damage_issue}".strip(),
                    cost=po_item_cost,
                )
                db.session.add(report)

            if po:
                # Check if PO is fully received
                all_received = True
                for pi in po.items:
                    if pi.received_quantity < pi.quantity:
                        all_received = False
                        break
                po.status = "received" if all_received else "partial"

            db.session.commit()
            item_summary = ", ".join([f"{i.get('product')} ({i.get('quantity')})" for i in items])
            log_activity("Receive Goods", f"Received goods: {item_summary}. PO: {po_id if po_id else 'Direct'}")

            return jsonify(
                {"message": "Goods received. Batch created. Pending Admin Approval."}
            )

        except Exception as e:
            db.session.rollback()
            return jsonify({"message": str(e)}), 500

    else:
        return render_template("receive.html")


@app.route("/staff/get-pending-pos")
@staff_required
def get_pending_pos():
    # Get List of POs that are pending or partial
    pos = PurchaseOrder.query.filter(
        PurchaseOrder.status.in_(["pending", "partial"])
    ).all()
    results = []
    for po in pos:
        try:
            supplier = Supplier.query.get(po.supplier_id)
            results.append(
                {
                    "id": po.id,
                    "supplier": supplier.name if supplier else "Unknown",
                    "date": po.created_at.strftime("%Y-%m-%d"),
                    "expected_date": po.expected_delivery_date.strftime("%Y-%m-%d"),
                }
            )
        except Exception as e:
            pass

    return jsonify(results)


@app.route("/staff/get-po-details/<int:id>")
@staff_required
def get_po_details(id):
    po = PurchaseOrder.query.get_or_404(id)
    supplier = Supplier.query.get(po.supplier_id)
    items = []
    for i in po.items:
        remaining = i.quantity - i.received_quantity
        if remaining > 0:
            items.append(
                {
                    "product_name": i.product_name,
                    "expected_qty": i.quantity,
                    "received_so_far": i.received_quantity,
                    "remaining_qty": remaining,
                    "expected_price": i.expected_price,
                }
            )

    return jsonify(
        {
            "id": po.id,
            "supplier": supplier.name if supplier else "Unknown",
            "items": items,
        }
    )


@app.route("/staff/issue")
@staff_required
def staff_issue_goods_page():
    return render_template("issue.html")


@app.route("/staff/get-recipients")
@staff_required
def get_recipients():
    staff = User.query.filter(User.role == "staff", User.id != session["user_id"]).all()
    recipients = [s.username for s in staff]
    return jsonify(recipients)


@app.route("/staff/requests")
@staff_required
def staff_my_requests_page():
    return render_template("my_requests.html")


@app.route("/staff/my-requests")
@staff_required
def staff_my_requests():
    # Only show requests that are not direct customer sales (i.e., not status='approved' and type='issued')
    reports = (
        InventoryReport.query.filter(
            InventoryReport.staff_id == session["user_id"],
            ~(
                (InventoryReport.type == "issued")
                & (InventoryReport.status == "approved")
            ),
        )
        .order_by(InventoryReport.created_at.desc())
        .all()
    )
    return jsonify(
        [
            {
                "date": r.created_at.strftime("%Y-%m-%d"),
                "product": r.product_name,
                "type": r.type,
                "quantity": r.quantity,
                "status": r.status,
                "remarks": r.reason,
            }
            for r in reports
        ]
    )


@app.route("/staff/sync-offline-issue", methods=["POST"])
@staff_required
def sync_offline_issue():
    data = request.json
    items = data.get("items", [])
    issued_to = data.get("issued_to")
    remarks = data.get("remarks")

    if not items:
        # If single item structure (fallback or simple case)
        if "product" in data:
            items = [data]
        else:
            return jsonify({"message": "No items to issue"}), 400
    # 1. Validate all items first
    products_to_update = []

    for item in items:
        product_name = item.get("product")
        quantity = int(item.get("quantity", 0))

        product = Product.query.filter_by(name=product_name).first()
        if not product:
            return jsonify({"message": f"Product '{product_name}' not found"}), 404

        # Note: In offline mode, stock might have changed.
        # But we must still validate to prevent negative stock.
        if product.quantity < quantity:
            return (
                jsonify(
                    {
                        "message": f"Insufficient stock for '{product_name}'. Available: {product.quantity}"
                    }
                ),
                400,
            )

        products_to_update.append(
            {
                "product": product,
                "quantity": quantity,
                "cost": item.get("line_total", quantity * product.selling_price),
            }
        )

    # 2. Process updates if validation passes
    try:
        for p_data in products_to_update:
            product = p_data["product"]
            quantity = p_data["quantity"]
            cost = p_data["cost"]

            product.quantity -= quantity

            # FIFO Batch Deduction
            quantity_to_deduct = quantity
            batches = (
                Batch.query.filter(
                    Batch.product_name == product.name, Batch.current_quantity > 0
                )
                .order_by(Batch.expiry_date.asc(), Batch.created_at.asc())
                .all()
            )

            for batch in batches:
                if quantity_to_deduct <= 0:
                    break
                if batch.current_quantity >= quantity_to_deduct:
                    batch.current_quantity -= quantity_to_deduct
                    quantity_to_deduct = 0
                else:
                    quantity_to_deduct -= batch.current_quantity
                    batch.current_quantity = 0

            report = InventoryReport(
                product_name=product.name,
                category=product.category,
                quantity=quantity,
                type="issued",
                status="approved",
                staff_id=session["user_id"],
                reason=(
                    f"Issued to: {issued_to}. {remarks} (Offline Synced)"
                    if issued_to
                    else f"{remarks} (Offline Synced)"
                ),
                cost=cost,
            )
            db.session.add(report)

        db.session.commit()
        item_summary = ", ".join([f"{p_data['product'].name} ({p_data['quantity']})" for p_data in products_to_update])
        log_activity("Offline Issue Sync", f"Synced offline issue: {item_summary}. Issued to: {issued_to}")
        return jsonify({"message": "Offline issue synced successfully"})

    except Exception as e:
        db.session.rollback()
        return jsonify({"message": f"Transaction failed: {str(e)}"}), 500


@app.route("/staff/issue-goods", methods=["POST"])
@staff_required
def issue_goods():
    data = request.json
    items = data.get("items", [])
    issued_to = data.get("issued_to")
    remarks = data.get("remarks")

    if not items:
        return jsonify({"message": "No items to issue"}), 400

    products_to_update = []

    # Validation Phase
    for item in items:
        product_name = item.get("product")
        quantity = int(item.get("quantity", 0))

        product = Product.query.filter_by(name=product_name).first()
        if not product:
            return jsonify({"message": f"Product '{product_name}' not found"}), 404
        if product.quantity < quantity:
            return jsonify({"message": f"Insufficient stock for '{product_name}'"}), 400

        products_to_update.append(
            {
                "product": product,
                "quantity": quantity,
                "cost": item.get("line_total", quantity * product.selling_price),
            }
        )

    # Execution Phase
    try:
        for p_data in products_to_update:
            product = p_data["product"]
            quantity = p_data["quantity"]
            cost = p_data["cost"]

            product.quantity -= quantity

            # FIFO Batch Deduction
            quantity_to_deduct = quantity
            batches = (
                Batch.query.filter(
                    Batch.product_name == product.name, Batch.current_quantity > 0
                )
                .order_by(Batch.expiry_date.asc(), Batch.created_at.asc())
                .all()
            )

            for batch in batches:
                if quantity_to_deduct <= 0:
                    break
                if batch.current_quantity >= quantity_to_deduct:
                    batch.current_quantity -= quantity_to_deduct
                    quantity_to_deduct = 0
                else:
                    quantity_to_deduct -= batch.current_quantity
                    batch.current_quantity = 0

            report = InventoryReport(
                product_name=product.name,
                category=product.category,
                quantity=quantity,
                type="issued",
                status="approved",
                staff_id=session["user_id"],
                reason=f"Issued to: {issued_to}. {remarks}" if issued_to else remarks,
                cost=cost,
            )
            db.session.add(report)

        db.session.commit()
        item_summary = ", ".join([f"{p_data['product'].name} ({p_data['quantity']})" for p_data in products_to_update])
        log_activity("Issue Goods", f"Issued goods: {item_summary}. Issued to: {issued_to}")
        return jsonify({"message": "Items issued successfully"})
    except Exception as e:
        db.session.rollback()
        return jsonify({"message": f"Error: {str(e)}"}), 500


@app.route("/staff/get-product-stock")
@staff_required
def get_product_stock():
    products = Product.query.all()
    return jsonify([
        {"name": p.name, "current_stock": p.quantity}
        for p in products
    ])


@app.route("/staff/expiry")
@staff_required
def staff_expiry_damage_page():
    products = Product.query.all()
    return render_template("expiry_damage.html", products=products)


@app.route("/staff/report-damage", methods=["POST"])
@staff_required
def report_damage():
    data = request.json
    product_name = data.get("product")
    issue_type = data.get("issue_type")
    quantity = int(data.get("quantity", 0))
    date_detected = data.get("date_detected")
    remarks = data.get("remarks")

    product = Product.query.filter_by(name=product_name).first()

    # Convert date string to object to prevent strftime errors later
    report_date = db.func.now()
    if date_detected:
        try:
            report_date = datetime.strptime(date_detected, "%Y-%m-%d")
        except:
            pass

    # Create InventoryReport entry with type 'expired' or 'damaged'
    report = InventoryReport(
        product_name=product_name,
        category=product.category if product else "Uncategorized",
        quantity=quantity,
        type=issue_type.lower(),  # 'expired' or 'damaged'
        status="pending",
        reason=remarks,
        staff_id=session["user_id"],
        created_at=report_date,
    )
    db.session.add(report)
    db.session.commit()
    log_activity("Report Damage/Expiry", f"Reported {issue_type} for {quantity} {product_name}. Reason: {remarks}")
    return jsonify({"message": "Report submitted for admin approval!"})


@app.route("/staff/my-damage-reports")
@staff_required
def my_damage_reports():
    reports = (
        InventoryReport.query.filter_by(staff_id=session["user_id"])
        .filter(InventoryReport.type.in_(["expired", "damaged"]))
        .order_by(InventoryReport.created_at.desc(), InventoryReport.id.desc())
        .all()
    )
    return jsonify(
        [
            {
                "date": r.created_at.strftime("%Y-%m-%d") if hasattr(r.created_at, 'strftime') else str(r.created_at),
                "product": r.product_name,
                "type": r.type.capitalize(),
                "quantity": r.quantity,
                "status": r.status,
            }
            for r in reports
        ]
    )


# --- Automated Order Fulfilment ---
@app.route("/staff/place-order", methods=["POST"])
@staff_required
def place_order():
    data = request.json
    purpose = data.get("purpose", "Not specified")
    product = Product.query.get(data["product_id"])
    if not product or product.quantity < data["quantity"]:
        return jsonify({"status": "failed", "message": "Insufficient stock"}), 400

    # Create order in pending status - stock is NOT deducted yet
    order = Order(
        product_id=product.id,
        staff_id=session["user_id"],
        quantity=data["quantity"],
        status="pending",
    )
    db.session.add(order)
    db.session.add(
        InventoryReport(
            product_name=product.name,
            category=product.category,
            quantity=data["quantity"],
            type="requisition",
            status="pending",
            staff_id=session["user_id"],
            reason=f"Staff Requisition. Purpose: {purpose}",
            cost=data["quantity"] * product.selling_price,
        )
    )
    db.session.commit()
    return jsonify({"status": "pending", "message": "Requisition submitted for approval"})



@app.route("/staff/place-order-page")
@staff_required
def place_order_page():
    return render_template("place_order.html")


@app.route("/staff/my-orders")
@staff_required
def my_orders():
    # Only show orders placed by this staff
    orders = (
        Order.query.filter_by(staff_id=session["user_id"])
        .order_by(Order.created_at.desc())
        .all()
    )
    result = []
    for o in orders:
        product = Product.query.get(o.product_id)
        result.append(
            {
                "date": o.created_at.strftime("%Y-%m-%d"),
                "product": product.name if product else "Unknown",
                "quantity": o.quantity,
                "status": o.status,
            }
        )
    return jsonify(result)


@app.route("/admin/all-orders")
@admin_required
def all_orders():
    orders = Order.query.order_by(Order.created_at.desc()).all()
    result = []
    for o in orders:
        product = Product.query.get(o.product_id)
        staff = User.query.get(o.staff_id)
        result.append(
            {
                "date": o.created_at.strftime("%Y-%m-%d"),
                "product": product.name if product else "Unknown",
                "quantity": o.quantity,
                "status": o.status,
                "staff": staff.username if staff else "Unknown",
            }
        )
    return jsonify(result)


# --- Logout ---
@app.route("/logout")
def logout():
    if "user_id" in session:
        user = User.query.get(session["user_id"])
        if user:
            user.is_logged_in = False
            db.session.commit()
    session.clear()
    return redirect("/login")


# --- Approve/Reject Requests ---
@app.route("/admin/approve/<int:id>", methods=["POST"])
@admin_required
def approve_request(id):
    try:
        req = InventoryReport.query.get_or_404(id)
        if req.status != "pending":
            return jsonify({"message": "Request already processed"}), 400
        product = Product.query.filter_by(name=req.product_name).first()
        if not product:
            return jsonify({"message": "Product not found"}), 404
        if req.type in ["issued", "damaged", "expired", "requisition"]:

            if product.quantity < req.quantity:
                return jsonify({"message": "Insufficient stock"}), 400

            # FIFO Batch Deduction
            quantity_to_deduct = req.quantity
            batches = (
                Batch.query.filter(
                    Batch.product_name.ilike(req.product_name), Batch.current_quantity > 0
                )
                .order_by(Batch.expiry_date.asc(), Batch.created_at.asc())
                .all()
            )

            for batch in batches:
                if quantity_to_deduct <= 0:
                    break

                if batch.current_quantity >= quantity_to_deduct:
                    batch.current_quantity -= quantity_to_deduct
                    quantity_to_deduct = 0
                else:
                    quantity_to_deduct -= batch.current_quantity
                    batch.current_quantity = 0

            # Update total product quantity
            product.quantity -= req.quantity
        elif req.type == "received":
            product.quantity += req.quantity
            
            # Approve associated batch
            if req.batch_id:
                batch = Batch.query.get(req.batch_id)
                if batch:
                    batch.status = "approved"

            if "Expiry:" in req.reason:
                expiry_str = req.reason.split("Expiry:")[1].split(".")[0].split(",")[0].strip()
                # Parse the expiry string into a date object for SQLite compatibility
                try:
                    expiry_date_obj = datetime.strptime(expiry_str, "%Y-%m-%d").date()
                    product.expiry_date = expiry_date_obj
                except (ValueError, TypeError):
                    # Fallback if the format is invalid
                    pass
        req.status = "approved"
        
        # Sync with Order model if it's a requisition
        if req.type == "requisition":
            # Match by staff, product, quantity and pending status within reasonable time window
            order = Order.query.filter_by(
                staff_id=req.staff_id,
                product_id=product.id,
                quantity=req.quantity,
                status="pending"
            ).order_by(Order.created_at.desc()).first()
            if order:
                order.status = "fulfilled"

        db.session.commit()
        log_activity("Approve Request", f"Approved {req.type} request #{req.id} for {req.quantity} {req.product_name} (Staff: {req.staff_id})")

        return jsonify({"message": "Request approved successfully"}), 200
    except Exception as e:
        return jsonify({"message": str(e)}), 500


@app.route("/admin/reject/<int:id>", methods=["POST"])
@admin_required
def reject_request(id):
    try:
        data = request.json or {}
        req = InventoryReport.query.get_or_404(id)
        req.status = "rejected"
        req.admin_remark = data.get("remark", "Rejected by admin")
        db.session.commit()
        log_activity("Reject Request", f"Rejected {req.type} request #{req.id} for {req.product_name}. Remark: {req.admin_remark}")
        return jsonify({"message": "Request rejected successfully"}), 200
    except Exception as e:
        return jsonify({"message": str(e)}), 500


# --- Recent Updates for Staff ---
@app.route("/staff/my-updates")
@staff_required
def my_updates():
    reports = (
        InventoryReport.query.filter_by(staff_id=session["user_id"])
        .order_by(InventoryReport.created_at.desc())
        .limit(5)
    )
    return jsonify(
        [
            {
                "product": r.product_name,
                "type": r.type,
                "quantity": r.quantity,
                "status": r.status,
                "date": r.created_at.strftime("%Y-%m-%d"),
            }
            for r in reports
        ]
    )


@app.route("/staff/dashboard-data")
@staff_required
def staff_dashboard_data():
    # 1. Total Stock (Global)
    total_stock = db.session.query(db.func.sum(Product.quantity)).scalar() or 0

    # 2. Low Stock (Global < 10)
    low_stock = Product.query.filter(Product.quantity < 10).count()

    # 3. Near Expiry (Batches expiring in next 7 days)
    # Filter: Current Qty > 0 AND Expiry between Today and Today+7
    today = date.today()
    next_week = today + timedelta(days=7)
    near_expiry = Batch.query.filter(
        Batch.status == "approved",
        Batch.current_quantity > 0,
        Batch.expiry_date >= today,
        Batch.expiry_date <= next_week,
    ).count()

    # 4. My Pending Requests
    my_requests = InventoryReport.query.filter_by(
        staff_id=session["user_id"], status="pending"
    ).count()

    unread_messages = Message.query.filter_by(recipient_id=session["user_id"], is_read=False).count()

    return jsonify(
        {
            "stock": total_stock,
            "low_stock": low_stock,
            "near_expiry": near_expiry,
            "my_requests": my_requests,
            "unread_messages": unread_messages,
        }
    )


@app.route("/staff/near-expiry-products")
@staff_required
def staff_near_expiry_products():
    today = date.today()
    next_week = today + timedelta(days=7)

    batches = (
        Batch.query.filter(
            Batch.status == "approved",
            Batch.current_quantity > 0,
            Batch.expiry_date >= today,
            Batch.expiry_date <= next_week,
        )
        .order_by(Batch.expiry_date.asc())
        .all()
    )

    results = []
    for b in batches:
        # Get product unit/category
        p = Product.query.get(b.product_id)
        results.append(
            {
                "name": b.product_name,
                "category": p.category if p else "Unknown",
                "quantity": b.current_quantity,
                "unit": p.unit if p else "Unit",
                "expiry_date": b.expiry_date.strftime("%Y-%m-%d"),
            }
        )

    return jsonify(results)


@app.route("/staff/low-stock-products")
@staff_required
def staff_low_stock_products():
    # Get all products with quantity < 10
    low_stock_products = (
        Product.query.filter(Product.quantity < 10)
        .order_by(Product.quantity.asc())
        .all()
    )

    results = []
    for p in low_stock_products:
        results.append(
            {
                "name": p.name,
                "category": p.category,
                "quantity": p.quantity,
                "unit": p.unit,
            }
        )

    return jsonify(results)


# --- Purchase Order & Supplier Management ---
@app.route("/admin/suppliers-page")
@admin_required
def suppliers_page():
    # You might want a dedicated page, but for now we'll just return JSON for the dropdown
    suppliers = Supplier.query.all()
    return jsonify([{"id": s.id, "name": s.name} for s in suppliers])


@app.route("/admin/add-supplier", methods=["POST"])
@admin_required
def add_supplier():
    data = request.json
    if Supplier.query.filter_by(name=data["name"]).first():
        return jsonify({"message": "Supplier already exists"}), 400

    supplier = Supplier(name=data["name"], contact_info=data.get("contact_info", ""))
    db.session.add(supplier)
    db.session.commit()
    return jsonify({"message": "Supplier added successfully", "id": supplier.id})


@app.route("/admin/create-po-page")
@admin_required
def create_po_page():
    return render_template("create_po.html")


@app.route("/admin/create-po", methods=["POST"])
@admin_required
def create_po():
    data = request.json
    supplier_id = data.get("supplier_id")
    expected_date_str = data.get("expected_delivery_date")
    items = data.get("items", [])

    if not supplier_id or not items or not expected_date_str:
        return jsonify({"message": "Supplier, delivery date, and items are required"}), 400

    # Ensure supplier exists
    supplier = Supplier.query.get(supplier_id)
    if not supplier:
        return jsonify({"message": "Invalid supplier ID"}), 400

    # Validate Date
    try:
        expected_date = datetime.strptime(expected_date_str, "%Y-%m-%d").date()
        if expected_date < date.today():
            return jsonify({"message": "Expected delivery date cannot be in the past"}), 400
    except ValueError:
        return jsonify({"message": "Invalid date format. Expected YYYY-MM-DD"}), 400

    try:
        po = PurchaseOrder(
            supplier_id=supplier_id,
            expected_delivery_date=expected_date,
            status="pending",
        )
        db.session.add(po)
        db.session.flush()  # Get PO ID

        for item in items:
            product_name = item.get("product_name", "").strip()
            if not product_name:
                raise ValueError("Product name is missing or empty")

            try:
                quantity = int(item.get("quantity", 0))
                expected_price = float(item.get("expected_price", 0))
            except (ValueError, TypeError):
                raise ValueError("Quantity and expected price must be numeric")

            if quantity <= 0:
                raise ValueError(f"Quantity for '{product_name}' must be greater than 0")
            if expected_price < 0:
                raise ValueError(f"Expected price for '{product_name}' cannot be negative")

            po_item = PurchaseOrderItem(
                purchase_order_id=po.id,
                product_name=product_name,
                quantity=quantity,
                expected_price=expected_price,
            )
            db.session.add(po_item)

        db.session.commit()
        item_summary = ", ".join([f"{i.get('product_name')} ({i.get('quantity')})" for i in items])
        log_activity("Create PO", f"Created PO #{po.id} for supplier ID {supplier_id}. Items: {item_summary}")
        return jsonify({"message": "Purchase Order created successfully"})
    except ValueError as ve:
        db.session.rollback()
        return jsonify({"message": str(ve)}), 400
    except Exception as e:
        db.session.rollback()
        return jsonify({"message": "An error occurred while creating the PO"}), 500


@app.route("/admin/get-all-pos")
@admin_required
def get_all_pos():
    pos = PurchaseOrder.query.order_by(PurchaseOrder.created_at.desc()).all()
    results = []
    for po in pos:
        supplier = Supplier.query.get(po.supplier_id)
        results.append(
            {
                "id": po.id,
                "supplier": supplier.name if supplier else "Unknown",
                "date": po.created_at.strftime("%Y-%m-%d"),
                "expected_date": (
                    po.expected_delivery_date.strftime("%Y-%m-%d")
                    if po.expected_delivery_date
                    else "N/A"
                ),
                "status": po.status,
                "item_count": len(po.items),
            }
        )
    return jsonify(results)
@app.route("/admin/logs")
@admin_required
def admin_logs_page():
    return render_template("admin_logs.html")


@app.route("/admin/logs-data")
@admin_required
def admin_logs_data():
    logs = (
        AuditLog.query.order_by(AuditLog.created_at.desc())
        .limit(200) # Show last 200 logs
        .all()
    )
    return jsonify(
        [
            {
                "id": log.id,
                "user": log.user.username if log.user else "System/Unknown",
                "action": log.action,
                "details": log.details,
                "ip": log.ip_address,
                "date": log.created_at.strftime("%Y-%m-%d %H:%M:%S"),
            }
            for log in logs
        ]
    )


# --- Messaging System ---
@app.route("/admin/messages")
@admin_required
def admin_messages_page():
    staff_members = User.query.filter_by(role="staff").all()
    return render_template("admin_messages.html", staff_members=staff_members)


@app.route("/admin/send-message", methods=["POST"])
@admin_required
def send_message():
    data = request.json
    print(f"DEBUG: Received message data: {data}")
    recipient_id = data.get("recipient_id")
    content = data.get("content")

    if not recipient_id or not content:
        return jsonify({"message": "Recipient and content required"}), 400
    try:
        # 1. Ensure IDs are integers
        try:
            s_id = int(session.get("user_id"))
            r_id = int(recipient_id)
        except (ValueError, TypeError):
            return jsonify({"message": "Invalid user IDs"}), 400

        # 2. Validate recipient exists
        recipient = User.query.get(r_id)
        if not recipient:
            return jsonify({"message": f"Recipient with ID {r_id} not found"}), 404

        # 3. Create and save message
        msg = Message(
            sender_id=s_id, 
            recipient_id=r_id, 
            content=content,
        )
    
        db.session.add(msg)
        db.session.commit()
        try:
            log_activity("Send Message", f"Sent message to {recipient.username} (ID: {r_id})")
        except Exception as log_err:
            print(f"DEBUG: log_activity failed: {log_err}")
            # Don't fail the whole request if just logging fails, 
            # but we already committed the message.
        return jsonify({"message": "Message sent successfully"})
    except Exception as e:
        db.session.rollback()
        print(f"DEBUG: Error in send_message: {str(e)}")
        return jsonify({"message": f"Server Error: {str(e)}"}), 500


@app.route("/admin/my-messages", methods=["GET"])
@admin_required
def admin_my_messages():
    """Admin endpoint to get messages from staff"""
    messages = (
        Message.query.filter_by(recipient_id=session["user_id"])
        .order_by(Message.created_at.desc())
        .all()
    )
    return jsonify(
        [
            {
                "id": m.id,
                "sender": m.sender.username,
                "content": m.content,
                "date": m.created_at.isoformat(),
                "is_read": m.is_read,
            }
            for m in messages
        ]
    )


@app.route("/admin/mark-message-read/<int:message_id>", methods=["POST"])
@admin_required
def admin_mark_message_read(message_id):
    """Mark a message as read by admin"""
    msg = Message.query.get(message_id)

    if not msg:
        return jsonify({"message": "Message not found"}), 404

    if msg.recipient_id != session["user_id"]:
        return jsonify({"message": "Unauthorized"}), 403

    msg.is_read = True
    db.session.commit()
    return jsonify({"message": "Message marked as read"})


@app.route("/staff/messages")
@staff_required
def staff_messages_page():
    return render_template("staff_messages.html")


@app.route("/staff/send-message-to-admin", methods=["POST"])
@staff_required
def send_message_to_admin():
    """Staff endpoint to send message to admin"""
    data = request.json
    content = data.get("content")

    if not content:
        return jsonify({"message": "Content required"}), 400

    try:
        # 1. Get the first admin user
        admin = User.query.filter_by(role="admin").first()
        if not admin:
            return jsonify({"message": "No admin available to receive messages"}), 500

        # 2. Create and save message
        msg = Message(
            sender_id=int(session["user_id"]), 
            recipient_id=admin.id, 
            content=content,
        )
        db.session.add(msg)
        db.session.commit()
        try:
            log_activity("Send Message to Admin", f"Staff sent message to admin (ID: {admin.id})")
        except:
            pass
        return jsonify({"message": "Message sent successfully"})
    except Exception as e:
        db.session.rollback()
        print(f"DEBUG: Error in send_message_to_admin: {str(e)}")
        return jsonify({"message": f"Server Error: {str(e)}"}), 500



@app.route("/staff/my-messages", methods=["GET"])
@staff_required
def staff_my_messages():
    """Staff endpoint to get messages from admin"""
    messages = (
        Message.query.filter_by(recipient_id=session["user_id"])
        .order_by(Message.created_at.desc())
        .all()
    )
    return jsonify(
        [
            {
                "id": m.id,
                "sender": "Admin",
                "content": m.content,
                "date": m.created_at.isoformat(),
                "is_read": m.is_read,
            }
            for m in messages
        ]
    )


@app.route("/staff/mark-message-read/<int:message_id>", methods=["POST"])
@staff_required
def staff_mark_message_read(message_id):
    """Mark a message as read by staff"""
    msg = Message.query.get(message_id)

    if not msg:
        return jsonify({"message": "Message not found"}), 404

    if msg.recipient_id != session["user_id"]:
        return jsonify({"message": "Unauthorized"}), 403

    msg.is_read = True
    db.session.commit()
    return jsonify({"message": "Message marked as read"})


@app.route("/admin/sent-messages", methods=["GET"])
@admin_required
def admin_sent_messages():
    """Admin endpoint to get messages sent to staff (viewing their read status)"""
    messages = (
        Message.query.filter_by(sender_id=session["user_id"])
        .order_by(Message.created_at.desc())
        .all()
    )
    return jsonify(
        [
            {
                "id": m.id,
                "recipient": m.recipient.username if m.recipient else "Unknown",
                "content": m.content,
                "date": m.created_at.isoformat(),
                "is_read": m.is_read,
                "read_at": m.created_at.isoformat() if m.is_read else None,
            }
            for m in messages
        ]
    )


@app.route("/staff/sent-messages", methods=["GET"])
@staff_required
def staff_sent_messages():
    """Staff endpoint to get messages sent to admin (viewing their read status)"""
    messages = (
        Message.query.filter_by(sender_id=session["user_id"])
        .order_by(Message.created_at.desc())
        .all()
    )
    return jsonify(
        [
            {
                "id": m.id,
                "recipient": "Admin",
                "content": m.content,
                "date": m.created_at.isoformat(),
                "is_read": m.is_read,
                "read_at": m.created_at.isoformat() if m.is_read else None,
            }
            for m in messages
        ]
    )


# --- Power BI API ---
API_KEY = os.environ.get("POWERBI_API_KEY", "powerbi_secret_key")


@app.route("/api/v1/data/<table_name>", methods=["GET"])
def get_table_data(table_name):
    pk = request.args.get("api_key")
    if pk != API_KEY:
        return jsonify({"message": "Unauthorized"}), 401

    model_map = {
        "products": Product,
        "reports": InventoryReport,
        "users": User,
        "batches": Batch,
        "suppliers": Supplier,
        "pos": PurchaseOrder,
        "po_items": PurchaseOrderItem,
        "orders": Order,
        "messages": Message,
    }

    if table_name not in model_map:
        return jsonify({"message": "Table not found"}), 404

    model = model_map[table_name]
    data = model.query.all()

    results = []
    for item in data:
        row = {}
        for column in item.__table__.columns:
            value = getattr(item, column.name)
            if isinstance(value, (date, datetime)):
                row[column.name] = value.isoformat()
            else:
                row[column.name] = value
        results.append(row)

    return jsonify(results)

@cache.memoize(timeout=3600)
def get_heatmap_chart():

    results = load_results()

    fig = plot_heatmap(results)

    return pio.to_html(
        fig,
        full_html=False
    )


@cache.memoize(timeout=3600)
def get_forecast_chart(pid, model):

    results = load_results()

    test = results[pid]["test"]

    preds = results[pid]["results"][model]["pred"]

    fig = plot_forecasts(
        test,
        preds,
        model
    )

    return pio.to_html(
        fig,
        full_html=False
    )


@cache.memoize(timeout=3600)
def get_decomposition_chart(pid, model):

    results = load_results()

    test = results[pid]["test"]

    fig = plot_decomposition(
        test,
        model
    )

    return pio.to_html(
        fig,
        full_html=False
    )


@cache.memoize(timeout=3600)
def get_comparison_chart(pid):

    results = load_results()

    metrics_dict = {
        model: results[pid]["results"][model]["metrics"]
        for model in results[pid]["results"]
    }

    fig = plot_model_comparison(
        metrics_dict
    )

    return pio.to_html(
        fig,
        full_html=False
    )


@cache.memoize(timeout=3600)
def get_radar_chart(pid):

    results = load_results()

    metrics_dict = {
        model: results[pid]["results"][model]["metrics"]
        for model in results[pid]["results"]
    }

    fig = plot_radar_chart(
        metrics_dict
    )

    return pio.to_html(
        fig,
        full_html=False
    )

@cache.cached(timeout=300)
@app.route("/inventory-dashboard")
@admin_required
def inventory_dashboard():

    results = load_results()

    product_ids = list(results.keys())

    product_names = [
        results[pid]["test"]["product_name"].iloc[0]
        for pid in product_ids
    ]

    # -------------------------
    # OVERVIEW TAB
    # -------------------------

    heatmap_chart = get_heatmap_chart()

    # -------------------------
    # PRODUCT FORECAST TAB
    # -------------------------

    product_forecast_charts = {}

    for pid in product_ids:

        test = results[pid]["test"]

        product_name = test["product_name"].iloc[0]

        product_forecast_charts[product_name] = {}

        for model in [
            "Prophet",
            "XGBoost",
            "LightGBM",
            "RandomForest",
            "Ensemble"
        ]:

            product_forecast_charts[product_name][model] = {

                "forecast_chart": get_forecast_chart(
                    pid,
                    model
                ),

                "decomposition_chart": get_decomposition_chart(
                    pid,
                    model
                )
            }

    # -------------------------
    # MODEL COMPARISON TAB
    # -------------------------

    pid = product_ids[0]

    comparison_chart = get_comparison_chart(pid)

    radar_chart = get_radar_chart(pid)

    # -------------------------
    # INVENTORY OPTIMIZATION
    # -------------------------

    inventory_data = []

    for pid in product_ids[:5]:

        pname = results[pid]["test"]["product_name"].iloc[0]

        test = results[pid]["test"]

        forecast = results[pid]["results"]["Ensemble"]["pred"]

        avg_lead = test["lead_time_days"].mean()

        reorder_point = forecast.mean() * avg_lead

        safety_stock = forecast.std() * 1.65

        stock_risk = (
            test["stock_level"].iloc[-1]
            < reorder_point + safety_stock
        )

        inventory_data.append({
            "product_name": pname,
            "reorder_point": round(reorder_point, 1),
            "safety_stock": round(safety_stock, 1),
            "stock_risk": stock_risk
        })

    # -------------------------
    # RENDER TEMPLATE
    # -------------------------

    return render_template(
        "inventory_dashboard.html",

        results=results,

        product_ids=product_ids,

        product_names=product_names,

        heatmap_chart=heatmap_chart,

        product_forecast_charts=product_forecast_charts,

        comparison_chart=comparison_chart,

        radar_chart=radar_chart,

        inventory_data=inventory_data
    )

# --- Main ---
if __name__ == "__main__":
    with app.app_context():
        db.create_all()
        # Add a default product if none exist
        if Product.query.count() == 0:
            db.session.add(
                Product(name="Rice", category="Grains", unit="Kg", quantity=100)
            )
            db.session.add(
                Product(
                    name="Milk Packets", category="Dairy", unit="Packets", quantity=50
                )
            )
            db.session.add(
                Product(name="Sugar", category="Grains", unit="Kg", quantity=80)
            )
            db.session.commit()
    app.run(debug=False)
