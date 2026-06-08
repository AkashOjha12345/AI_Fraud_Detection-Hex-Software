document.addEventListener("DOMContentLoaded", function () {

    const form = document.querySelector("form");

    form.addEventListener("submit", function (event) {

        const amount = document.querySelector('input[name="amount"]').value;
        const oldBalance = document.querySelector('input[name="oldbalanceOrg"]').value;
        const newBalance = document.querySelector('input[name="newbalanceOrig"]').value;

        if (amount === "" || oldBalance === "" || newBalance === "") {
            alert("Please fill all fields!");
            event.preventDefault();
            return;
        }

        if (amount < 0 || oldBalance < 0 || newBalance < 0) {
            alert("Values cannot be negative!");
            event.preventDefault();
            return;
        }

        if (isNaN(amount) || isNaN(oldBalance) || isNaN(newBalance)) {
            alert("Please enter valid numbers!");
            event.preventDefault();
            return;
        }

        alert("Transaction is being analyzed...");
    });

});